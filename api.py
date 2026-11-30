"""FastAPI service around the RAG pipeline in ask.py.

Run locally:   uvicorn api:app --reload        then open http://127.0.0.1:8000  (interactive docs: /docs)
Endpoints:     GET /            the chat page
               POST /ask        answer a question from the filings (with guardrails)
               GET /chunks/{id} the exact excerpt behind a source, so an answer can be checked
               POST /feedback   thumbs up or down on an answer
               GET /filings     which filings are indexed        GET /health   liveness check
Settings (environment variables):
    GOOGLE_API_KEY            required, used for embeddings and answers
    API_KEY                   if set, /ask, /chunks and /feedback require the header X-API-Key
    RATE_LIMIT_PER_MINUTE     /ask requests per client per minute (default 20)
    CACHE_DIR                 where the caches and the feedback file are written
"""
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import chromadb
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

import agent
import ask

API_KEY = os.getenv("API_KEY")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
CHUNK_LIMIT_PER_MINUTE = 60     # viewing excerpts is cheap, so it gets a roomier budget
FEEDBACK_LIMIT_PER_MINUTE = 20
STATIC_DIR = Path(__file__).parent / "static"

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set")
    app.state.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    app.state.collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)
    log.info("index loaded: %d chunks, version %s", app.state.collection.count(), ask.index_version())
    yield


TAGS = [
    {"name": "Ask", "description": "Answer questions from the SEC filings. Every answer is checked against the filings, or the reply is \"I don't know\"."},
    {"name": "Evidence", "description": "Read the exact passage behind a source, so an answer can be verified."},
    {"name": "Feedback", "description": "Tell us whether an answer was helpful."},
    {"name": "Operations", "description": "Health and what is indexed."},
]
app = FastAPI(title="Document Intelligence Agent", version="1.1", lifespan=lifespan, openapi_tags=TAGS)


# ---------------------------------------------------------------- a request id on everything
_REQUEST_ID = re.compile(r"[0-9a-f]{12}")


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an id, return it in X-Request-ID, and log one line per request, so a user's
    complaint ("my answer was wrong") can be traced to exactly one log line. An id supplied by a proxy
    is kept only if it has our safe format (so it cannot be used to forge log lines)."""
    incoming = request.headers.get("x-request-id", "")
    request.state.request_id = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    log.info("%s %s -> %d in %dms [req %s]", request.method, request.url.path, response.status_code,
             (time.perf_counter() - started) * 1000, request.state.request_id)
    return response


# ---------------------------------------------------------------- request / response models
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What were Apple's total net sales in fiscal 2025?"])
    tickers: list[str] | None = Field(default=None, max_length=5, description="limit to these companies, e.g. [\"AAPL\"]")
    years: list[int] | None = Field(default=None, max_length=5, description="limit to these fiscal years")
    all_years: bool = False
    mode: Literal["vector", "hybrid", "keyword"] = ask.DEFAULT_MODE
    use_cache: bool = True
    agent: bool = Field(default=False, description="split comparisons across companies or years into parts and merge them (about 4 model calls instead of 1)")


class Source(BaseModel):
    id: str
    ticker: str
    form: str  # "10-K", or "10-K/A" for an amendment
    fiscal_year: int
    section: str
    matched: bool  # false = a neighboring chunk added for context


class Scope(BaseModel):
    companies: list[str]
    fiscal_years: list[int]
    description: str
    mode: str


class AskResponse(BaseModel):
    request_id: str  # also in the X-Request-ID header; send it back with feedback
    answer: str
    refused: bool = False  # true = "I don't know": the filings do not support an answer
    reason: str | None = None  # why it was refused (no_filing, low_relevance, model_declined, ...)
    quotes: list[str] = []  # text from the filings that supports the answer
    cached: bool
    fallback_used: bool = False  # true = the backup answer model replied because the main one failed
    search_fallback: bool = False  # true = embedding failed, so keyword (BM25) search found the excerpts
    agent: dict | None = None  # present when agent=true: whether the question was split, the parts, and model calls
    scope: Scope
    sources: list[Source]
    elapsed_ms: int


class Chunk(BaseModel):
    id: str
    ticker: str
    form: str
    fiscal_year: int
    filing_date: str
    section: str
    text: str


class Feedback(BaseModel):
    request_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$", description="the request_id of the answer being rated")
    question: str = Field(min_length=3, max_length=500)
    rating: Literal["up", "down"]
    refused: bool | None = None
    reason: str | None = Field(default=None, max_length=40)
    comment: str | None = Field(default=None, max_length=500)


# ---------------------------------------------------------------- protection: API key and rate limit
def check_api_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and not (x_api_key and hmac.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


_hits = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limiter(bucket, limit):
    """A sliding one-minute window per client and per endpoint group (bucket), so viewing excerpts does
    not use up the budget for asking questions. In memory, so each container counts separately.
    `limit` is a function, read at request time."""
    def dependency(request: Request):
        forwarded = request.headers.get("x-forwarded-for", "")
        client = forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")
        now = time.time()
        with _hits_lock:
            window = _hits[(client, bucket)]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= limit():
                retry = int(60 - (now - window[0])) + 1
                raise HTTPException(status_code=429, detail="Too many requests", headers={"Retry-After": str(retry)})
            window.append(now)
    return dependency


rate_limit = rate_limiter("ask", lambda: RATE_LIMIT_PER_MINUTE)
chunk_limit = rate_limiter("chunks", lambda: CHUNK_LIMIT_PER_MINUTE)
feedback_limit = rate_limiter("feedback", lambda: FEEDBACK_LIMIT_PER_MINUTE)


def upstream_error(e):
    """Translate a Google API failure into an HTTP error the caller can act on."""
    if isinstance(e, genai_errors.APIError) and getattr(e, "code", None) == 429:
        log.warning("Google API quota exhausted")
        return HTTPException(status_code=503, detail="The AI service is at its usage limit. Try again later.", headers={"Retry-After": "300"})
    log.exception("upstream failure")
    return HTTPException(status_code=502, detail="The AI service failed to respond.")


# ---------------------------------------------------------------- operations
@app.get("/health", tags=["Operations"], summary="Liveness check")
def health(request: Request):
    """Liveness check for the load balancer: touches the local index only, never Google."""
    return {
        "status": "ok",
        "chunks": request.app.state.collection.count(),
        "index_version": ask.index_version(),
        "model": ask.MODEL,
        "fallback_model": ask.FALLBACK_MODEL or None,
    }


_filings_cache = {}


@app.get("/filings", tags=["Operations"], summary="Which filings are indexed")
def filings(request: Request):
    """Which company-years are indexed (cached per index version)."""
    version = ask.index_version()
    if _filings_cache.get("version") != version:
        counts = defaultdict(int)
        for m in request.app.state.collection.get(include=["metadatas"])["metadatas"]:
            counts[(m["ticker"], m["fiscal_year"], m["form"], m["filing_date"])] += 1
        rows = [
            {"ticker": t, "fiscal_year": fy, "form": f, "filing_date": d, "chunks": n}
            for (t, fy, f, d), n in sorted(counts.items())
        ]
        _filings_cache.update(version=version, rows=rows)
    return _filings_cache["rows"]


# ---------------------------------------------------------------- ask
@app.post("/ask", response_model=AskResponse, tags=["Ask"], summary="Ask a question about the filings",
          dependencies=[Depends(check_api_key), Depends(rate_limit)])
def ask_question(req: AskRequest, request: Request):
    started = time.perf_counter()
    state = request.app.state
    try:
        # Guardrails are always on for the API. max_attempts=2: a web request should fail fast
        # rather than wait through long retries.
        answer = agent.answer if req.agent else ask.answer_question
        out = answer(
            state.client, state.collection, req.question,
            guardrails=True, use_cache=req.use_cache, max_attempts=2,
            tickers=[t.upper() for t in req.tickers] if req.tickers else None,
            years=req.years, all_years=req.all_years, mode=req.mode,
        )
    except Exception as e:
        raise upstream_error(e)

    result = out["retrieval"]  # None when no stored filing matched the company or year asked about
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info("ask mode=%s refused=%s reason=%s cached=%s fallback=%s keyword_fallback=%s %dms [req %s]", req.mode, out["refused"], out["reason"], out["cached"], out.get("fallback_used", False), out.get("search_fallback", False), elapsed_ms, request.state.request_id)
    return AskResponse(
        request_id=request.state.request_id,
        answer=out["answer"],
        refused=out["refused"],
        reason=out["reason"],
        quotes=out["quotes"],
        cached=out["cached"],
        fallback_used=out.get("fallback_used", False),
        search_fallback=out.get("search_fallback", False),
        agent=out.get("agent"),
        scope=Scope(
            companies=sorted({g[0] for g in result["groups"]}) if result else [],
            fiscal_years=sorted({g[1] for g in result["groups"]}) if result else [],
            description=result["description"] if result else "no matching filing",
            mode=result["mode"] if result else req.mode,
        ),
        sources=[
            Source(id=cid, ticker=m["ticker"], form=m["form"], fiscal_year=m["fiscal_year"], section=m["section"], matched=cid in result["matched"])
            for cid, _, m in (result["chunks"] if result else [])
        ],
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------- evidence
_CHUNK_ID = re.compile(r"[A-Z]{2,5}-10-K(?:-A)?-\d{4}-\d{2}-\d{2}-\d{4}")


@app.get("/chunks/{chunk_id}", response_model=Chunk, tags=["Evidence"], summary="Read the passage behind a source",
         dependencies=[Depends(check_api_key), Depends(chunk_limit)])
def get_chunk(chunk_id: str, request: Request):
    """The exact text of one indexed passage, so the user can check an answer against the filing.
    The id must have the shape of our chunk ids (for example AAPL-10-K-2025-10-31-0037)."""
    if not _CHUNK_ID.fullmatch(chunk_id):
        raise HTTPException(status_code=422, detail="That is not a valid source id.")
    found = request.app.state.collection.get(ids=[chunk_id])
    if not found["ids"]:
        raise HTTPException(status_code=404, detail="No such source.")
    document, meta = found["documents"][0], found["metadatas"][0]
    return Chunk(
        id=chunk_id, ticker=meta["ticker"], form=meta["form"], fiscal_year=meta["fiscal_year"],
        filing_date=meta["filing_date"], section=meta["section"],
        text=document.split("\n\n", 1)[1] if "\n\n" in document else document,  # drop the label line we add for the model
    )


# ---------------------------------------------------------------- feedback
_feedback_lock = threading.Lock()


@app.post("/feedback", status_code=201, tags=["Feedback"], summary="Rate an answer",
          dependencies=[Depends(check_api_key), Depends(feedback_limit)])
def post_feedback(body: Feedback, request: Request):
    """Append one rating to a local file (one JSON object per line). No IP address or other identity is
    stored. On a deployed container this file is temporary: a real service would use a database."""
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **body.model_dump(), "feedback_request_id": request.state.request_id}
    path = ask.CACHE_DIR / "feedback.jsonl"
    with _feedback_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "saved"}


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(STATIC_DIR / "index.html")
