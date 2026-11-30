import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import logging
import time
from difflib import SequenceMatcher
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

import guardrails as G

load_dotenv()

CHROMA_DIR = "data/chroma"
COLLECTION = "filings"
# Where the two caches are written. A deployed container sets this to a writable path.
CACHE_DIR = Path(os.getenv("CACHE_DIR", "data"))
_cache_lock = threading.Lock()
_used = threading.local()  # the model that answered the current request
log = logging.getLogger("ask")

MODEL =os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Backup answer model, tried when MODEL fails (outage or quota). Same SDK and key; its quota is separate. Empty = off.
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIMS = 768

CANDIDATES = 20  # chunks taken from each of vector search and keyword search before fusion
RRF_K = 60  # reciprocal rank fusion constant
# Vector search is the default: on the held-out question set it reached 98% recall against 91%
# for the tuned hybrid and 59% for keyword alone (2026-10-22). Hybrid and keyword stay available.
DEFAULT_MODE = "vector"
# Hybrid tuning, chosen on the first evaluation set: with equal weights and stop words kept,
# keyword search pushed correct vector hits out of the top 5 (93% recall vs 100%).
KEYWORD_WEIGHT = 0.3
DROP_STOPWORDS = True

# Company names/tickers that, when mentioned in a question, restrict the search to that company.
COMPANIES = {
    "AAPL": ("aapl", "apple"),
    "MSFT": ("msft", "microsoft"),
    "AMZN": ("amzn", "amazon"),
    "TSLA": ("tsla", "tesla"),
    "ACN": ("acn", "accenture"),
}

# Questions about change over time need every stored year, not just the latest filing.
TREND_WORDS = ("trend", "over time", "over the years", "history", "historically", "evolve", "year over year", "yoy", "each year", "past few years")

PROMPT = """You answer questions about SEC 10-K filings using only the excerpts below.
- Base every statement on the excerpts. If they do not contain the answer, or look cut off, say so instead of guessing.
- Each excerpt is labeled with its company and fiscal year. Say which fiscal year a figure or statement comes from, and never mix figures from different years.
- Cite the source of each fact in square brackets using the excerpt's label, e.g. [AAPL FY2025 Item 7].
- An excerpt labelled 10-K/A comes from an amendment to that year's annual report (usually adding directors, pay and ownership); mention that when you rely on it.
- Quote figures exactly as written, with their units (the tables are usually in millions).

Excerpts:
{context}

Question: {question}"""


# Used when guardrails are on: the model must say whether the excerpts answer the question, and
# back the answer with exact quotations, so guardrails.py can check both against the excerpts.
GUARDED_PROMPT = """You answer questions about SEC 10-K filings using ONLY the excerpts below. A wrong answer is worse than no answer: if the excerpts do not clearly state what was asked, say so.

Reply with one JSON object and nothing else:
{{"answerable": true or false, "answer": "...", "quotes": ["...", "..."]}}

Rules
- answerable is true only if the excerpts explicitly state the answer for the company, fiscal year and measure asked about, or the answer is a simple calculation (a margin, share, percentage, difference or total) of figures the filings actually report, whose every input figure is explicitly stated in the excerpts for the right company, fiscal year and measure, and you show those inputs and the arithmetic. Never calculate a hypothetical or counterfactual: a question with "if", "suppose", "assume", "without", "would have been" or "had not", or that changes a figure, removes a product or segment, or assumes an event that did not happen. The filings report what happened, not what would have happened, so for those answerable is false even if the arithmetic is easy. Never substitute a related company, a different fiscal year, a different measure (for example gross margin for net sales), or your own knowledge. If any input is missing, or you are not sure which figure is which, answerable is false and answer is an empty string.
- quotes: copy 1 to 4 passages that directly support the answer. Each quote must be ONE contiguous piece of text copied character for character from a single place in the excerpts (a table row, copied whole, is fine). Never join separate lines, tidy or reformat a table, shorten a row, or add a heading that is not there. If a figure needs its column heading, give the heading and the row as two separate quotes.
- answer: write a complete, well-explained reply for a person, the way a knowledgeable analyst would brief a colleague. Do not just report the figure that was asked for. Structure it as short paragraphs: (1) the direct answer in one sentence; (2) the context around it: the prior-year (and earlier) figures, the size and direction of the change, and how the figure breaks down (segments, products, regions) when the excerpts give that; (3) the reasons and explanations the excerpts give for it, such as the drivers management names, and any related figures or risks the excerpts mention that help the reader understand it. Use every relevant fact in the excerpts, typically 5 to 10 sentences, and use a short bullet list when comparing several items. Plain, friendly language, and explain financial terms briefly if a layperson might not know them. Everything you say must come from the excerpts: never add reasons, outlook, opinions or background they do not state. Do not mention "the excerpts" or "the provided text"; say "Apple reported", not "according to the excerpts". Work out which figure belongs to which year before you write, and never correct yourself inside the answer (no "or rather"). Do not add percentages or differences the excerpts do not state unless you also give the two figures they come from.
- State the fiscal year of every figure, quote figures exactly as written with their units (tables are usually in millions), and cite each fact in square brackets with the excerpt's label, e.g. [AAPL FY2025 Item 7]. An excerpt labelled 10-K/A comes from an amendment to that year's annual report; say so when you rely on it.
- A difference, total or percentage is allowed only if you also state the figures it was calculated from, and those figures come from the excerpts.

Excerpts:
{context}

Question: {question}"""

# Relevance guardrail: if even the closest chunk is farther than this (cosine distance), the question
# is not about anything in the filings and the model is not called. Calibrated on the evaluation
# questions: answerable ones reach at most 0.343, the off-topic ones start at 0.408. The subtle
# unanswerable questions (a real company, a thing it never did) sit at 0.31 to 0.34, inside the
# answerable range, so they are caught later by the model's own "answerable" flag and the
# quotation / figure / citation checks. This is a coarse net on purpose.
MAX_DISTANCE = 0.38

FUZZY_NAME_RATIO = 0.84  # similarity a word needs to count as a misspelt company name


def detect_tickers(question):
    """Companies mentioned in the question, by ticker or name. Names tolerate small typos
    ("Microsft", "Accenure", "Aple") but only for words of four or more letters that are a close
    match. Checked against every 4-10 letter word in the filings: no ordinary word ("apply",
    "amazing", "ample", "maple") is taken for a company."""
    words = re.findall(r"[a-z]+", question.lower())
    found = []
    for ticker, (symbol, name) in COMPANIES.items():
        if symbol in words or any(
            w == name or (len(w) >= 4 and SequenceMatcher(None, w, name).ratio() >= FUZZY_NAME_RATIO)
            for w in words
        ):
            found.append(ticker)
    return found


def detect_years(question):
    return sorted({int(y) for y in re.findall(r"\b(?:fy\s?)?(20[12]\d)\b", question.lower())})


# Words that appear in almost every question and carry no search signal for BM25.
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in into is it its of on or "
    "that the their this to was were what when where which who why with over between each "
    "than then there these those they his her we our you your can could would should".split()
)


def tokenize(text, drop_stopwords=False):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS] if drop_stopwords else tokens


def chunk_id(meta, position):
    # Chunk ids use "10-K-A" for the form "10-K/A" (the id mirrors the chunk file name).
    return f"{meta['ticker']}-{meta['form'].replace('/', '-')}-{meta['filing_date']}-{position:04d}"


_available = {}  # (index version, chunk count) -> {ticker: {fiscal years}}; one entry, rebuilt when the index changes


def _available_filings(collection):
    """Which fiscal years are indexed for each company. Reading the metadata of every chunk took
    about 200 ms per question (measured), so it is read once per index version."""
    key = (index_version(), collection.count())
    if key not in _available:
        found = {}
        for m in collection.get(include=["metadatas"])["metadatas"]:
            found.setdefault(m["ticker"], set()).add(m["fiscal_year"])
        _available.clear()
        _available[key] = found
    return _available[key]


def build_where(collection, tickers, years, all_years):
    """Chroma filter for the requested companies and fiscal years. With no year given,
    only each company's latest filing is searched. Returns (where, description, groups)."""
    available = _available_filings(collection)
    scope = tickers or sorted(available)

    if years:
        groups = [(t, y) for t in scope for y in years if y in available.get(t, ())]
        description = f"fiscal year {', '.join(map(str, years))}"
    elif all_years:
        groups = [(t, y) for t in scope for y in sorted(available.get(t, ()))]
        description = "all stored fiscal years"
    else:
        groups = [(t, max(available[t])) for t in scope if t in available]
        description = "latest filing per company"

    if not groups:
        have = "; ".join(
            f"{t}: " + ", ".join(f"FY{y}" for y in sorted(v)) for t, v in sorted(available.items())
        )
        raise LookupError(f"I only have these filings: {have}.")

    return _where(groups), description, groups


def _where(groups):
    """Chroma filter matching exactly the given (ticker, fiscal year) filings."""
    clauses = [{"$and": [{"ticker": t}, {"fiscal_year": y}]} for t, y in groups]
    return clauses[0] if len(clauses) == 1 else {"$or": clauses}


QUERY_CACHE = CACHE_DIR / "query_embeddings.json"  # question -> embedding, saved between runs
_query_vectors = None


def embed_query(client, question):
    """Embed a question, caching on disk so a repeated question costs no embedding quota."""
    global _query_vectors
    if _query_vectors is None:
        _query_vectors = json.loads(QUERY_CACHE.read_text()) if QUERY_CACHE.exists() else {}
    key = f"{EMBEDDING_MODEL}|{EMBEDDING_DIMS}|{question}"
    if key not in _query_vectors:
        vector = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY", output_dimensionality=EMBEDDING_DIMS
            ),
        ).embeddings[0].values
        with _cache_lock:
            _query_vectors[key] = vector
            QUERY_CACHE.parent.mkdir(parents=True, exist_ok=True)
            QUERY_CACHE.write_text(json.dumps(_query_vectors))
    return _query_vectors[key]


def vector_search(collection, client, question, where):
    """Nearest chunks by meaning. Also returns the distance of the closest one (cosine distance:
    0 = identical, larger = less related), which the relevance guardrail uses."""
    hits = collection.query(
        query_embeddings=[embed_query(client, question)],
        n_results=CANDIDATES,
        where=where,
        include=["metadatas", "distances"],
    )
    ids = hits["ids"][0]
    return ids, dict(zip(ids, hits["metadatas"][0])), (hits["distances"][0][0] if ids else None)


INDEX_VERSION_FILE = Path("data/index_version.txt")  # written by embed_chunks.py after every sync
_bm25_indexes = {}  # (scope, stop-word setting, index size, index version) -> BM25 index, in memory


def index_version():
    return INDEX_VERSION_FILE.read_text().strip() if INDEX_VERSION_FILE.exists() else ""


def keyword_search(collection, question, where, drop_stopwords=False):
    """BM25 over the chunks in scope: finds exact terms (figures, names) that embeddings blur.
    The index for a scope is built once per process and rebuilt when the index version changes,
    which covers chunks replaced by different text even when the chunk count stays the same."""
    key = (json.dumps(where, sort_keys=True), drop_stopwords, collection.count(), index_version())
    if key not in _bm25_indexes:
        found = collection.get(where=where, include=["documents", "metadatas"])
        bm25 = BM25Okapi([tokenize(d, drop_stopwords) for d in found["documents"]])
        _bm25_indexes[key] = (found["ids"], found["metadatas"], bm25)
    all_ids, all_metas, bm25 = _bm25_indexes[key]

    scores = bm25.get_scores(tokenize(question, drop_stopwords))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:CANDIDATES]
    order = [i for i in order if scores[i] > 0]
    ids = [all_ids[i] for i in order]
    return ids, {all_ids[i]: all_metas[i] for i in order}


def fuse(rankings, metas, top_k, n_groups, weights=None):
    """Weighted reciprocal rank fusion of the rankings, keeping each company/year group from
    crowding out the rest."""
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for ranking, weight in zip(rankings, weights):
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0) + weight / (RRF_K + rank + 1)

    cap = math.ceil(top_k / n_groups) if n_groups > 1 else top_k
    per_group, picked = {}, []
    for cid in sorted(scores, key=scores.get, reverse=True):
        group = (metas[cid]["ticker"], metas[cid]["fiscal_year"])
        if per_group.get(group, 0) < cap:
            per_group[group] = per_group.get(group, 0) + 1
            picked.append(cid)
        if len(picked) == top_k:
            break
    return picked


def _search(collection, client, question, where, groups, mode, top_k, keyword_weight, drop_stopwords):
    """Rank the chunks inside `where` by the chosen mode and keep the best `top_k`.
    Returns (matched ids, metadata by id, search methods that found each id, best vector distance)."""
    rankings, weights, metas, sources = [], [], {}, {}
    best_distance = None
    if mode in ("hybrid", "vector"):
        try:
            embed_query(client, question)  # cached, so vector_search below does not call Google again
        except Exception as e:
            # The embedding service is down or out of quota. Keyword search needs no embedding, so
            # answer from that instead of failing; the caller is told through _used.keyword_fallback.
            log.warning("question embedding failed (%s); using keyword search instead", str(e)[:80])
            _used.keyword_fallback = True
            mode = "keyword"
    if mode in ("hybrid", "vector"):
        ids, m, best_distance = vector_search(collection, client, question, where)
        rankings.append(ids); weights.append(1.0); metas.update(m)
        for cid in ids:
            sources.setdefault(cid, set()).add("vector")
    if mode in ("hybrid", "keyword"):
        ids, m = keyword_search(collection, question, where, drop_stopwords)
        rankings.append(ids); weights.append(keyword_weight); metas.update(m)
        for cid in ids:
            sources.setdefault(cid, set()).add("keyword")
    return fuse(rankings, metas, top_k, len(groups), weights), metas, sources, best_distance


def retrieve(collection, client, question, tickers=None, years=None, all_years=False,
             mode=DEFAULT_MODE, top_k=5, neighbors=1, year_filter=True,
             keyword_weight=KEYWORD_WEIGHT, drop_stopwords=DROP_STOPWORDS):
    """Find the chunks that answer `question`. Explicit tickers/years win; otherwise they are
    detected from the question. With year_filter=False every stored year is searched.
    Raises LookupError when no stored filing matches the requested scope."""
    _used.keyword_fallback = False
    tickers = tickers or detect_tickers(question)
    named = bool(tickers)
    years = years or detect_years(question)
    if not year_filter:
        years, all_years = [], True
    else:
        all_years = all_years or (not years and any(w in question.lower() for w in TREND_WORDS))
    where, description, groups = build_where(collection, tickers, years, all_years)

    # Comparisons across companies or years need enough matches to cover every group.
    if len(groups) > 1:
        top_k = min(max(top_k, 3 * len(groups)), 15)

    # When the question names two or more companies, search each on its own so one company's
    # strong matches cannot crowd out another's answer. When no company is named (all of them
    # are in scope by default) the best matches may all belong to one company, so search once.
    by_company = {}
    for group in groups:
        by_company.setdefault(group[0], []).append(group)
    if named and len(by_company) > 1:
        searches = list(by_company.values())
    else:
        searches = [groups]
    per_search = math.ceil(top_k / len(searches))

    matched, metas, sources, distances = [], {}, {}, []
    for search_groups in searches:
        ids, m, s, best = _search(
            collection, client, question, _where(search_groups), search_groups,
            mode, per_search, keyword_weight, drop_stopwords,
        )
        matched += ids
        metas.update(m)
        sources.update(s)
        if best is not None:
            distances.append(best)

    wanted = set(matched)
    for cid in matched:
        meta = metas[cid]
        for offset in range(-neighbors, neighbors + 1):
            if meta["position"] + offset >= 0:
                wanted.add(chunk_id(meta, meta["position"] + offset))

    # Keyword search can match nothing at all; Chroma rejects an empty id list.
    found = collection.get(ids=sorted(wanted)) if wanted else {"ids": [], "documents": [], "metadatas": []}  # ids past the end of a filing are skipped
    chunks = sorted(
        zip(found["ids"], found["documents"], found["metadatas"]),
        key=lambda c: (c[2]["ticker"], c[2]["fiscal_year"], c[2]["position"]),
    )
    return {
        "chunks": chunks,
        "matched": matched,
        "sources": sources,
        "groups": groups,
        "description": description,
        "mode": mode,
        "best_distance": min(distances) if distances else None,  # None when no vector search ran
        "keyword_fallback": getattr(_used, "keyword_fallback", False),  # embedding failed, BM25 was used
    }


def source_label(meta):
    """Label an excerpt by company, fiscal year and section. Amendments say so, so they are not
    confused with the original annual report of the same year."""
    form = " 10-K/A" if meta["form"] == "10-K/A" else ""
    return f"{meta['ticker']} FY{meta['fiscal_year']}{form} {meta['section']}"


def build_context(chunks):
    return "\n\n---\n\n".join(
        f"[{source_label(meta)}]\n{doc.split(chr(10) + chr(10), 1)[1]}" for _, doc, meta in chunks
    )


ANSWER_CACHE = CACHE_DIR / "answer_cache.json"
ANSWER_MAX_AGE_DAYS = 30
ANSWER_MAX_ENTRIES = 2000
_answers = None


def _answer_cache():
    global _answers
    if _answers is None:
        _answers = json.loads(ANSWER_CACHE.read_text(encoding="utf-8")) if ANSWER_CACHE.exists() else {}
    return _answers


def build_prompt(question, chunks, guarded=False):
    template = GUARDED_PROMPT if guarded else PROMPT
    return template.format(context=build_context(chunks), question=question)


def answer_key(question, chunks, guarded=False):
    """The key is a hash of the exact prompt plus the model name. Change the question, the
    retrieved excerpts (new filings, other search settings), the instructions or the model
    and the key changes, so a stale answer can never be served."""
    prompt = build_prompt(question, chunks, guarded)
    return hashlib.sha256(f"{MODEL}\n{prompt}".encode("utf-8")).hexdigest()


def _call_model(client, model, prompt, options, max_attempts, fallback_waiting):
    """One model, with retries. When a fallback is waiting it gets only one quick retry, and a
    quota error moves on at once, because sleeping 30 seconds is worse than asking the backup."""
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(model=model, contents=prompt, **options).text.strip()
        except Exception as e:
            # A spent daily quota will not recover within a retry, so stop retrying at once.
            quota = "PerDay" in str(e) or (fallback_waiting and "429" in str(e))
            if quota or attempt == max_attempts - 1 or (fallback_waiting and attempt >= 1):
                raise
            time.sleep(30 if "429" in str(e) else 2 ** (attempt + 1))


def _generate(client, prompt, options, max_attempts):
    """Call the main model, and the backup if it fails. Returns (text, the model that answered)."""
    models = [MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL and FALLBACK_MODEL != MODEL else [])
    for position, model in enumerate(models):
        more = position < len(models) - 1
        try:
            return _call_model(client, model, prompt, options, max_attempts, more), model
        except Exception as e:
            if not more:
                raise
            log.warning("model %s failed (%s); trying %s", model, str(e)[:80], models[position + 1])


def _cache_store(key, text):
    with _cache_lock:  # requests may run in parallel threads when served by the API
        cache = _answer_cache()
        cache[key] = {"answer": text, "model": MODEL, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        prune_answers(cache)
        ANSWER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        ANSWER_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def generate_answer(client, question, chunks, use_cache=True, max_attempts=5, guarded=False):
    """Ask the model. With guarded=True it is told to reply in JSON (see GUARDED_PROMPT) at
    temperature 0; the raw reply is returned for guardrails.parse_output to read."""
    prompt = build_prompt(question, chunks, guarded)
    key = answer_key(question, chunks, guarded)
    _used.model = MODEL
    if use_cache and key in _answer_cache():
        return _answer_cache()[key]["answer"]

    options = {}
    if guarded:
        options["config"] = types.GenerateContentConfig(response_mime_type="application/json", temperature=0, max_output_tokens=8192)
    text, model = _generate(client, prompt, options, max_attempts)
    _used.model = model  # which model really answered, read by answer_question

    # A fallback answer is not cached: the main model should be tried again next time it is asked.
    if use_cache and model == MODEL:
        _cache_store(key, text)
    return text


def complete(client, prompt, json_mode=True, use_cache=True, max_attempts=2, valid=None):
    """One model call outside the answer pipeline (planning, rewriting a query, merging answers),
    with the same backup model and cache. `valid(text)` decides whether a reply may be cached, so an
    unreadable reply is never saved. Returns (text, served from cache, model that answered)."""
    key = hashlib.sha256(f"{MODEL}|complete|{json_mode}|{prompt}".encode("utf-8")).hexdigest()
    if use_cache and key in _answer_cache():
        return _answer_cache()[key]["answer"], True, MODEL
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else None, temperature=0, max_output_tokens=8192)
    text, model = _generate(client, prompt, {"config": config}, max_attempts)
    if use_cache and model == MODEL and (valid is None or valid(text)):
        _cache_store(key, text)
    return text, False, model


def answer_question(client, collection, question, guardrails=True, use_cache=True, max_attempts=5, **retrieve_kwargs):
    """Retrieve, answer, and (with guardrails) answer only what the filings support.

    Returns a dict: answer, refused (bool), reason (code or None), quotes, cached (bool) and
    retrieval (the result of retrieve(), or None when no filing matched). With guardrails=False the
    model's plain answer is returned unchecked, and an unmatched scope raises LookupError."""
    try:
        result = retrieve(collection, client, question, **retrieve_kwargs)
    except LookupError as e:
        if not guardrails:
            raise
        return {**G.refusal("no_filing", str(e)), "quotes": [], "cached": False, "retrieval": None}

    out = {"quotes": [], "cached": False, "retrieval": result, "search_fallback": result.get("keyword_fallback", False)}
    distance = result["best_distance"]
    if guardrails and distance is not None and distance > MAX_DISTANCE:
        return {**G.refusal("low_relevance"), **out}  # nothing relevant: do not call the model
    if guardrails and out["search_fallback"] and not result["matched"]:
        return {**G.refusal("low_relevance"), **out}  # keyword search found nothing: there is no distance to judge by

    out["cached"] = use_cache and answer_key(question, result["chunks"], guardrails) in _answer_cache()
    raw = generate_answer(client, question, result["chunks"], use_cache, max_attempts, guarded=guardrails)
    out["raw"] = raw  # the model's unedited reply, kept so a refusal can be diagnosed
    out["model"] = getattr(_used, "model", MODEL)
    out["fallback_used"] = out["model"] != MODEL
    if not guardrails:
        return {"answer": raw, "refused": False, "reason": None, **out}

    parsed = G.parse_output(raw)
    if parsed is None:
        # Now and then a reply is not valid JSON (the longer, explanatory answers made this a little more likely).
        # Ask once more, and forget the bad reply so it is not served from the cache again.
        key = answer_key(question, result["chunks"], guardrails)
        with _cache_lock:
            if _answer_cache().pop(key, None) is not None:
                ANSWER_CACHE.write_text(json.dumps(_answer_cache(), ensure_ascii=False), encoding="utf-8")
        raw = generate_answer(client, question, result["chunks"], use_cache, max_attempts, guarded=guardrails)
        out["raw"] = raw
        out["model"] = getattr(_used, "model", MODEL)
        out["fallback_used"] = out["model"] != MODEL
        parsed = G.parse_output(raw)
    context = "\n\n".join(doc.split("\n\n", 1)[1] for _, doc, _ in result["chunks"])
    provided = {(meta["ticker"], meta["fiscal_year"]) for _, _, meta in result["chunks"]}
    verdict = G.verify(parsed, context, provided)
    if verdict:
        return {**verdict, **out}
    return {"answer": parsed["answer"], "refused": False, "reason": None, **{**out, "quotes": parsed["quotes"]}}


def prune_answers(cache, max_age_days=ANSWER_MAX_AGE_DAYS, max_entries=ANSWER_MAX_ENTRIES):
    """Drop old entries, then the oldest ones beyond max_entries. A stale entry can never be
    served (its key no longer matches), so this only stops the file growing forever."""
    cutoff = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - max_age_days * 86400))
    for key in [k for k, v in cache.items() if v["saved"] < cutoff]:
        del cache[key]
    for key in sorted(cache, key=lambda k: cache[k]["saved"])[: max(len(cache) - max_entries, 0)]:
        del cache[key]


def main():
    parser = argparse.ArgumentParser(description="Ask a question about the stored 10-K filings.")
    parser.add_argument("question")
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--year", type=int, action="append", help="limit to a fiscal year (repeatable)")
    parser.add_argument("--all-years", action="store_true", help="search every stored fiscal year")
    parser.add_argument("--mode", choices=["vector", "hybrid", "keyword"], default=DEFAULT_MODE)
    parser.add_argument("--top-k", type=int, default=5, help="chunks matched by search")
    parser.add_argument("--neighbors", type=int, default=1, help="chunks added on each side of a match")
    parser.add_argument("--show-context", action="store_true", help="print the excerpts sent to the model")
    parser.add_argument("--no-cache", action="store_true", help="ask the model again instead of reusing a saved answer")
    parser.add_argument("--no-guardrails", action="store_true", help="show the model's unchecked answer (for comparison)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)

    try:
        out = answer_question(
            client, collection, args.question,
            guardrails=not args.no_guardrails, use_cache=not args.no_cache,
            tickers=[t.upper() for t in args.ticker] if args.ticker else None,
            years=args.year, all_years=args.all_years,
            mode=args.mode, top_k=args.top_k, neighbors=args.neighbors,
        )
    except LookupError as e:
        sys.exit(str(e))
    result = out["retrieval"]

    if args.show_context and result:
        print(build_context(result["chunks"]), "\n" + "=" * 80)
    print(out["answer"])
    if out["refused"]:
        print(f"\n(no answer given: {out['reason']})")
    elif out["quotes"]:
        print("\nSupporting text:")
        for quote in out["quotes"]:
            print(f"  > {quote}")
    if out["cached"]:
        print("\n(answer served from cache; use --no-cache to ask the model again)")
    if result is None:
        return

    print("\nSources:")
    for cid, _, meta in result["chunks"]:
        if cid in result["matched"]:
            mark = f"* ({'+'.join(sorted(result['sources'][cid]))})"
        else:
            mark = "  neighbor"
        print(f" {cid}  FY{meta['fiscal_year']}  {meta['section'][:50]:<50}  {mark}")
    print(
        f"Scope: {', '.join(sorted({g[0] for g in result['groups']}))} | "
        f"{result['description']} | mode: {result['mode']}"
    )


if __name__ == "__main__":
    main()
