"""Latency and cost profile of the question-answering path.

For a mix of real evaluation questions it times each step separately, counts API calls and tokens,
and turns the tokens into dollars. Run:  python profile_latency.py

Prices (USD per 1M tokens), from https://ai.google.dev/gemini-api/docs/pricing, fetched 2026-10-23:
    gemini-3.5-flash-lite, standard paid tier: $0.30 input, $2.50 output (output includes thinking tokens)
    gemini-embedding-001 is NOT listed there; gemini-embedding-2 ($0.20 input) is used as a stand-in.
Check the page before relying on these numbers: prices change.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

import ask
import guardrails as G

load_dotenv()

PRICE_INPUT = 0.30
PRICE_OUTPUT = 2.50
PRICE_EMBED = 0.20

# (file, id): a mix of question kinds. The first group reaches the model; the last two never do.
SAMPLE = [
    ("eval/questions_final.json", i) for i in ("F01", "F07", "F12", "F16", "F21", "F23")
] + [("eval/questions_hard.json", "H22"), ("eval/questions_hard.json", "H18"), ("eval/questions_amend.json", "M01"),
     ("eval/questions_final.json", "X01"), ("eval/questions_final.json", "X03")]
OFF_TOPIC = ("eval/questions_final.json", "X14")   # stopped by the relevance guardrail
NO_FILING = ("eval/questions_final.json", "X09")   # stopped by the scope guardrail
COLD_QUESTION = "What were Apple's total net sales in the most recent fiscal year?"  # embedding is in the saved cache

current = defaultdict(float)  # seconds and counts for the question being measured


def timed(fn, key):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            current[key] += time.perf_counter() - start
            current[key + "_calls"] += 1
    return wrapper


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(p / 100 * (len(values) - 1))))]


def load(file, qid):
    return next(q for q in json.loads(Path(file).read_text(encoding="utf-8")) if q["id"] == qid)["question"]


def cold_start():
    """Time a fresh process: imports, opening the index, and the first versus the second query."""
    code = f"""
import json, os, time
t0 = time.perf_counter()
import ask
t1 = time.perf_counter()
import chromadb
from google import genai
col = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)
t2 = time.perf_counter()
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
t3 = time.perf_counter()
ask.retrieve(col, client, {COLD_QUESTION!r})
t4 = time.perf_counter()
ask.retrieve(col, client, {COLD_QUESTION!r})
t5 = time.perf_counter()
print(json.dumps(dict(import_code=t1-t0, open_index=t2-t1, make_client=t3-t2, first_query=t4-t3, second_query=t5-t4)))
"""
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, cwd=os.getcwd())
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (out.stderr or out.stdout)[-300:]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)

    # Keep the profile out of the real caches.
    ask.CACHE_DIR = Path("data/profile_tmp")
    ask.QUERY_CACHE = ask.CACHE_DIR / "query_embeddings.json"
    ask.ANSWER_CACHE = ask.CACHE_DIR / "answer_cache.json"
    ask._query_vectors, ask._answers = None, None
    for f in (ask.QUERY_CACHE, ask.ANSWER_CACHE):
        f.unlink(missing_ok=True)

    usage = []  # token usage of every model call, in order
    real_generate, real_embed = client.models.generate_content, client.models.embed_content

    def generate(*args, **kwargs):
        start = time.perf_counter()
        response = real_generate(*args, **kwargs)
        current["model"] += time.perf_counter() - start
        current["model_calls"] += 1
        u = response.usage_metadata
        current["tokens_in"] += (u.prompt_token_count or 0)
        current["tokens_out"] += (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return response

    client.models.generate_content = generate
    client.models.embed_content = timed(real_embed, "embed_api")
    ask.vector_search = timed(ask.vector_search, "vector_search")      # includes the embedding call
    ask.retrieve = timed(ask.retrieve, "retrieve")
    G.verify = timed(G.verify, "verify")

    def run(question, label, use_cache=True):
        current.clear()
        start = time.perf_counter()
        error = None
        try:
            out = ask.answer_question(client, collection, question, guardrails=True, use_cache=use_cache, max_attempts=1)
            outcome = out["reason"] or "answered"
        except Exception as e:  # for example a spent daily quota
            outcome, error = "error", str(e)[:90]
        total = time.perf_counter() - start
        row = dict(label=label, outcome=outcome, error=error, total=total, **dict(current))
        row["search"] = max(current["vector_search"] - current["embed_api"], 0.0)
        row["scope_fetch"] = max(current["retrieve"] - current["vector_search"], 0.0)
        row["other"] = max(total - current["retrieve"] - current["model"] - current["verify"], 0.0)
        row["cost"] = current["tokens_in"] * PRICE_INPUT / 1e6 + current["tokens_out"] * PRICE_OUTPUT / 1e6
        return row

    print("Cold start (a fresh process)...", flush=True)
    cold = cold_start()

    rows = []
    for file, qid in SAMPLE:
        q = load(file, qid) + " "                    # a trailing space makes the question new to every cache
        rows.append(run(q, f"{qid} first ask"))
        print(f"  {qid} first ask: {rows[-1]['total']*1000:6.0f} ms  [{rows[-1]['outcome']}]", flush=True)
    firsts = [r for r in rows if r["outcome"] != "error"]
    repeats = [run(load(f, i) + " ", f"{i} repeat") for f, i in SAMPLE[:len(SAMPLE)] if any(r["label"] == f"{i} first ask" and r["outcome"] != "error" for r in rows)]
    blocked = run(load(*OFF_TOPIC) + " ", "off-topic")
    nofiling = run(load(*NO_FILING) + " ", "no filing")

    # ------------------------------------------------------------------ report
    def ms(values):
        return f"{statistics.median(values)*1000:7.0f} {percentile(values, 95)*1000:7.0f} {min(values)*1000:7.0f} {max(values)*1000:7.0f}"

    to_model = [r for r in firsts if r.get("model_calls")]
    print(f"\nA. FIRST ASK, nothing cached ({len(to_model)} questions that reached the model; milliseconds)")
    print(f"   {'step':<34}{'median':>7} {'p95':>7} {'min':>7} {'max':>7}")
    for name, key in [("scope + fetch neighbours (local)", "scope_fetch"), ("question embedding (Google API)", "embed_api"),
                      ("vector search in Chroma (local)", "search"), ("answer generation (Google API)", "model"),
                      ("guardrail verification (local)", "verify"), ("prompt build + parsing (local)", "other"), ("TOTAL", "total")]:
        print(f"   {name:<34}{ms([r.get(key, 0.0) for r in to_model])}")
    share = statistics.median([r["model"] / r["total"] for r in to_model])
    print(f"   -> the model call is {share:.0%} of the median request; everything local is a few percent")

    if repeats:
        print(f"\nB. REPEAT of the same question, answer and embedding cached ({len(repeats)} questions)")
        print(f"   {'TOTAL':<34}{ms([r['total'] for r in repeats])}   model calls: {sum(r.get('model_calls', 0) for r in repeats):.0f}, embedding calls: {sum(r.get('embed_api_calls', 0) for r in repeats):.0f}")
    print("\nC. PATHS THAT NEVER REACH THE MODEL")
    for r in (blocked, nofiling):
        print(f"   {r['label']:<10} {r['total']*1000:7.0f} ms  [{r['outcome']}]  model calls: {r.get('model_calls', 0):.0f}, embedding calls: {r.get('embed_api_calls', 0):.0f}")

    print("\nD. COLD START of a fresh process (seconds)")
    if "error" in cold:
        print("   could not measure:", cold["error"])
    else:
        for k, label in [("import_code", "import the code (chromadb, google, bm25)"), ("open_index", "open the Chroma index"), ("make_client", "create the Google client"),
                         ("first_query", "first retrieval (embedding cached)"), ("second_query", "second retrieval")]:
            print(f"   {label:<42}{cold[k]:7.2f} s")
        print(f"   time from process start to first retrieval: {sum(cold[k] for k in ('import_code', 'open_index', 'make_client', 'first_query')):.2f} s")

    print("\nE. CALLS, TOKENS AND COST per question that reaches the model (guardrails on)")
    n = len(to_model)
    t_in = statistics.mean(r["tokens_in"] for r in to_model); t_out = statistics.mean(r["tokens_out"] for r in to_model)
    cost = statistics.mean(r["cost"] for r in to_model)
    print(f"   model calls: 1 | embedding calls: 1 | input tokens: {t_in:,.0f} (max {max(r['tokens_in'] for r in to_model):,.0f}) | output incl. thinking: {t_out:,.0f}")
    print(f"   answer cost at ${PRICE_INPUT}/M in, ${PRICE_OUTPUT}/M out: ${cost:.5f} per question  ->  ${cost*1000:.2f} per 1,000 questions")
    print(f"   of which input ${t_in*PRICE_INPUT/1e6:.5f}, output ${t_out*PRICE_OUTPUT/1e6:.5f}")
    q_tokens = 25
    print(f"   question embedding: about {q_tokens} tokens = ${q_tokens*PRICE_EMBED/1e6:.8f} (negligible; price is a stand-in)")
    for hit in (0.0, 0.3, 0.5):
        print(f"   with a {hit:.0%} answer-cache hit rate: ${cost*(1-hit)*1000:.2f} per 1,000 questions")

    total_chars = sum(len(r) for f in Path("data/chunks").glob("*.jsonl") for r in f.read_text(encoding="utf-8").splitlines())
    tokens = total_chars / 4
    print(f"\nF. ONE-TIME INDEXING: about {tokens/1e6:.1f}M tokens across {collection.count():,} chunks = about ${tokens*PRICE_EMBED/1e6:.2f} at the stand-in embedding price")
    errors = [r for r in rows + repeats + [blocked, nofiling] if r["outcome"] == "error"]
    if errors:
        print(f"\nNOTE: {len(errors)} request(s) failed, for example: {errors[0]['error']}")

    out = Path("eval/results") / f"profile-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(cold_start=cold, first=rows, repeat=repeats, off_topic=blocked, no_filing=nofiling,
                                   prices=dict(input=PRICE_INPUT, output=PRICE_OUTPUT, embed_standin=PRICE_EMBED)), indent=2), encoding="utf-8")
    print(f"\nsaved {out}")
    for f in (ask.QUERY_CACHE, ask.ANSWER_CACHE):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
