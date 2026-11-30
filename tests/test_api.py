"""Tests for the FastAPI service (api.py). Run from anywhere:  python tests/test_api.py

The model is replaced by a scripted stand-in, so no Google calls are made; retrieval runs against the real
index. The one question used, Q, already has its embedding in the saved cache, so nothing is embedded either.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the code uses paths relative to the project folder

from fastapi.testclient import TestClient  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402

import api  # noqa: E402
import ask  # noqa: E402

Q = "What were Apple's total net sales in the most recent fiscal year?"
results = []


def check(name, ok, extra=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{extra}]" if extra else ""))


calls = []
GOOD = {"answerable": True, "answer": "Apple's net sales were $416,161 million [AAPL FY2025 Item 7].",
        "quotes": ["Total net sales | 416,161 | 6 | 391,035 | 2 | 383,285"]}


def stub_answer(client, question, chunks, use_cache=True, max_attempts=5, guarded=False):
    calls.append(max_attempts)
    return json.dumps(GOOD)


tmp = Path(tempfile.mkdtemp())
ask.generate_answer = stub_answer
ask.CACHE_DIR = tmp                          # the feedback file goes here
ask.ANSWER_CACHE = tmp / "answer_cache.json"  # never touch the real answer cache
ask._answers = {}

with TestClient(api.app) as c:
    # ------------------------------------------------------------ operations
    r = c.get("/health"); j = r.json()
    check("GET /health", r.status_code == 200 and j["chunks"] == 1800 and j["status"] == "ok", f"chunks={j.get('chunks')} model={j.get('model')}")
    r = c.get("/filings"); rows = r.json()
    check("GET /filings lists 17 company-years (15 annual reports + 2 amendments)", r.status_code == 200 and len(rows) == 17 and sum(x["chunks"] for x in rows) == 1800 and sum(x["form"] == "10-K/A" for x in rows) == 2, f"{len(rows)} rows")
    r = c.get("/")
    check("GET / serves the chat page", r.status_code == 200 and "text/html" in r.headers["content-type"] and 'id="form"' in r.text)

    # ------------------------------------------------------------ ask
    r = c.post("/ask", json={"question": Q}); j = r.json()
    check("POST /ask happy path (supported answer, not refused)", r.status_code == 200 and "416,161" in j["answer"] and j["refused"] is False and j["reason"] is None, f"{j.get('elapsed_ms')} ms")
    check("  supporting quotes returned", j["quotes"] == GOOD["quotes"])
    check("  scope detected (Apple, latest filing)", j["scope"]["companies"] == ["AAPL"] and j["scope"]["fiscal_years"] == [2025] and j["scope"]["mode"] == "vector", str(j["scope"]))
    check("  sources include matched + neighbor chunks", any(s["matched"] for s in j["sources"]) and any(not s["matched"] for s in j["sources"]), f"{len(j['sources'])} sources")
    check("  web requests fail fast (max_attempts=2)", calls[-1] == 2)
    first_sources, ask_request_id = j["sources"], j["request_id"]

    check("validation: question too short -> 422", c.post("/ask", json={"question": "ab"}).status_code == 422)
    check("validation: bad mode -> 422", c.post("/ask", json={"question": Q, "mode": "nonsense"}).status_code == 422)
    check("validation: too many tickers -> 422", c.post("/ask", json={"question": Q, "tickers": list("ABCDEF")}).status_code == 422)

    n = len(calls)
    j = c.post("/ask", json={"question": Q, "tickers": ["AAPL"], "years": [2012]}).json()
    check("no filing for that year -> refused, says what exists", j["refused"] and j["reason"] == "no_filing" and "AAPL: FY2023, FY2024, FY2025" in j["answer"] and j["sources"] == [] and len(calls) == n, j["reason"])
    j = c.post("/ask", json={"question": "Who is the chief executive officer of Nvidia?"}).json()
    check("off-topic question -> refused before the model is called", j["refused"] and j["reason"] == "low_relevance" and len(calls) == n)
    ask.generate_answer = lambda *a, **k: json.dumps({"answerable": True, "answer": "Net sales were $499,999 million.", "quotes": GOOD["quotes"]})
    j = c.post("/ask", json={"question": Q}).json()
    check("model invents a figure -> refused (ungrounded_number)", j["refused"] and j["reason"] == "ungrounded_number")
    ask.generate_answer = lambda *a, **k: json.dumps({"answerable": False, "answer": "", "quotes": []})
    j = c.post("/ask", json={"question": Q}).json()
    check("model says the excerpts do not answer -> refused (model_declined)", j["refused"] and j["reason"] == "model_declined" and "don't know" in j["answer"])

    def quota_error(*a, **k):
        raise genai_errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}, None)

    def other_error(*a, **k):
        raise RuntimeError("boom")

    ask.generate_answer = quota_error
    r = c.post("/ask", json={"question": Q})
    check("Google quota error -> 503 + Retry-After", r.status_code == 503 and "Retry-After" in r.headers and "usage limit" in r.json()["detail"])
    ask.generate_answer = other_error
    r = c.post("/ask", json={"question": Q})
    check("unexpected upstream failure -> 502, no internals leaked", r.status_code == 502 and "boom" not in r.text)
    ask.generate_answer = stub_answer

    # ------------------------------------------------------------ request ids
    r = c.post("/ask", json={"question": Q})
    check("every response carries an X-Request-ID that matches the body", re.fullmatch(r"[0-9a-f]{12}", r.headers["X-Request-ID"]) and r.json()["request_id"] == r.headers["X-Request-ID"])
    r = c.get("/health", headers={"X-Request-ID": "abcdef012345"})
    check("a well-formed id from a proxy is kept", r.headers["X-Request-ID"] == "abcdef012345")
    r = c.get("/health", headers={"X-Request-ID": 'x" injected\nline'})
    check("a malformed id is replaced (no log forging)", re.fullmatch(r"[0-9a-f]{12}", r.headers["X-Request-ID"]) and "injected" not in r.headers["X-Request-ID"])
    check("errors also carry the id", re.fullmatch(r"[0-9a-f]{12}", c.post("/ask", json={"question": "ab"}).headers["X-Request-ID"]))

    # ------------------------------------------------------------ evidence
    cid = next(s["id"] for s in first_sources if s["matched"])
    r = c.get(f"/chunks/{cid}"); j = r.json()
    check("GET /chunks/{id} returns the passage behind a source", r.status_code == 200 and j["id"] == cid and j["ticker"] == "AAPL" and len(j["text"]) > 200, cid)
    check("  the label line added for the model is not shown to the user", not j["text"].startswith("AAPL 10-K FY2025"))
    j = c.get("/chunks/TSLA-10-K-A-2026-04-30-0000").json()
    check("  an amendment passage reports form 10-K/A", j.get("form") == "10-K/A" and j.get("fiscal_year") == 2025)
    check("  malformed id -> 422", c.get("/chunks/not-a-source").status_code == 422)
    check("  well-formed id that does not exist -> 404", c.get("/chunks/AAPL-10-K-2025-10-31-9999").status_code == 404)
    check("  path tricks do not reach anything", c.get("/chunks/..%2F..%2Fetc%2Fpasswd").status_code in (404, 422))

    # ------------------------------------------------------------ feedback
    good = {"request_id": ask_request_id, "question": Q, "rating": "up", "refused": False}
    r = c.post("/feedback", json=good)
    saved = [json.loads(line) for line in (tmp / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    check("POST /feedback -> 201 and is written to the file", r.status_code == 201 and len(saved) == 1 and saved[0]["rating"] == "up" and saved[0]["request_id"] == ask_request_id)
    check("  nothing identifying (no IP address) is stored", not any(k in saved[0] for k in ("ip", "client", "address", "host")))
    check("  bad rating -> 422", c.post("/feedback", json={**good, "rating": "meh"}).status_code == 422)
    check("  over-long comment -> 422", c.post("/feedback", json={**good, "comment": "x" * 501}).status_code == 422)
    check("  malformed request id -> 422", c.post("/feedback", json={**good, "request_id": "NOT-AN-ID"}).status_code == 422)

    # ------------------------------------------------------------ api key
    api.API_KEY = "secret"
    codes = [c.post("/ask", json={"question": Q}).status_code, c.post("/ask", json={"question": Q}, headers={"X-API-Key": "wrong"}).status_code,
             c.post("/ask", json={"question": Q}, headers={"X-API-Key": "secret"}).status_code]
    check("API key: missing/wrong -> 401, right -> 200", codes == [401, 401, 200], str(codes))
    check("API key also protects /chunks and /feedback", c.get(f"/chunks/{cid}").status_code == 401 and c.post("/feedback", json=good).status_code == 401
          and c.get(f"/chunks/{cid}", headers={"X-API-Key": "secret"}).status_code == 200)
    check("API key: /health stays open for the load balancer", c.get("/health").status_code == 200)
    api.API_KEY = None

    # ------------------------------------------------------------ rate limits
    api._hits.clear(); api.RATE_LIMIT_PER_MINUTE = 3
    codes = [c.post("/ask", json={"question": Q}).status_code for _ in range(5)]
    r = c.post("/ask", json={"question": Q})
    check("rate limit: 3 allowed then 429 + Retry-After", codes[:3] == [200, 200, 200] and codes[3:] == [429, 429] and "Retry-After" in r.headers, str(codes))
    check("  viewing excerpts has its own budget (not blocked while /ask is)", c.get(f"/chunks/{cid}").status_code == 200)
    check("  limit is per client address", c.post("/ask", json={"question": Q}, headers={"X-Forwarded-For": "203.0.113.9"}).status_code == 200)

    # ------------------------------------------------------------ documentation
    spec = c.get("/openapi.json").json()
    check("OpenAPI documents every endpoint, grouped by tag", {"/ask", "/chunks/{chunk_id}", "/feedback", "/filings", "/health"} <= set(spec["paths"]) and {t["name"] for t in spec["tags"]} == {"Ask", "Evidence", "Feedback", "Operations"})
    check("interactive docs page is served at /docs", c.get("/docs").status_code == 200)

print(f"\n{sum(results)}/{len(results)} API checks passed")
sys.exit(0 if all(results) else 1)
