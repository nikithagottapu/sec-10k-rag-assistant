"""End-to-end latency, token and cost percentiles over many real questions.

profile_latency.py times each step on a handful of questions; this one takes enough model-reaching questions
(default 100) for p90/p95/p99 to mean something, and then asks the same questions again to measure the cached path.
Run:  python profile_end_to_end.py [--n 100]
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

import ask
import guardrails as G
from profile_latency import PRICE_INPUT, PRICE_OUTPUT, current, percentile, timed

load_dotenv()


def row(name, values, unit=1000.0, fmt="{:8.0f}"):
    vals = [v * unit for v in values]
    cells = [statistics.mean(vals), percentile(vals, 50), percentile(vals, 90), percentile(vals, 95), percentile(vals, 99), max(vals)]
    print(f"   {name:<40}" + "".join(fmt.format(c) for c in cells))
    return dict(name=name, mean=cells[0], p50=cells[1], p90=cells[2], p95=cells[3], p99=cells[4], max=cells[5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="questions that reach the model")
    parser.add_argument("--interval", type=float, default=6.0, help="minimum seconds between requests (rate limit)")
    args = parser.parse_args()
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

    real_generate, real_embed = client.models.generate_content, client.models.embed_content

    def generate(*a, **k):
        start = time.perf_counter()
        response = real_generate(*a, **k)
        current["model"] += time.perf_counter() - start
        current["model_calls"] += 1
        u = response.usage_metadata
        current["tokens_in"] += u.prompt_token_count or 0
        current["tokens_out"] += (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return response

    client.models.generate_content = generate
    client.models.embed_content = timed(real_embed, "embed_api")
    ask.vector_search = timed(ask.vector_search, "vector_search")
    ask.retrieve = timed(ask.retrieve, "retrieve")
    G.verify = timed(G.verify, "verify")

    pool = sorted({q["question"] for f in Path("eval").glob("questions*.json") for q in json.loads(f.read_text(encoding="utf-8"))})
    print(f"{len(pool)} distinct questions available; collecting {args.n} that reach the model...\n", flush=True)

    firsts, texts, skipped, errors = [], [], {"low_relevance": 0, "no_filing": 0}, []
    last_start = 0.0
    for question in pool:
        if len(firsts) >= args.n:
            break
        text = question + " "  # a trailing space makes the question new to every cache
        out = None
        for attempt in range(3):
            # Space the requests out: the free tier has a per-minute limit. Waiting does not change the
            # latency of a request, which is timed from its own start.
            time.sleep(max(0.0, args.interval - (time.perf_counter() - last_start)))
            current.clear()
            last_start = start = time.perf_counter()
            try:
                out = ask.answer_question(client, collection, text, guardrails=True, use_cache=True, max_attempts=1)
                break
            except Exception as e:
                message = str(e)
                if "PerDay" in message:
                    errors.append(message[:100])
                    break
                if "429" in message:  # per-minute limit: wait it out, then retry this question
                    print("   rate limit; waiting 65 s", flush=True)
                    time.sleep(65)
                    continue
                errors.append(message[:100])
                break
        if out is None:
            if errors and ("PerDay" in errors[-1] or len(errors) >= 3):
                print("stopping early:", errors[-1])
                break
            continue
        total = time.perf_counter() - start
        if not current["model_calls"]:
            skipped[out["reason"] or "other"] = skipped.get(out["reason"] or "other", 0) + 1
            continue
        r = dict(total=total, **dict(current))
        r["search"] = max(current["vector_search"] - current["embed_api"], 0.0)
        r["scope_fetch"] = max(current["retrieve"] - current["vector_search"], 0.0)
        r["other"] = max(total - current["retrieve"] - current["model"] - current["verify"], 0.0)
        r["cost"] = current["tokens_in"] * PRICE_INPUT / 1e6 + current["tokens_out"] * PRICE_OUTPUT / 1e6
        r["refused"] = out["refused"]
        r["reason"] = out["reason"]
        r["question"] = question  # kept so a refusal can be traced to the question that caused it
        firsts.append(r)
        texts.append(text)
        if len(firsts) % 20 == 0:
            print(f"   {len(firsts)} done...", flush=True)

    if len(firsts) < 5:
        sys.exit(f"only {len(firsts)} samples collected; errors: {errors}")

    repeats = []
    for text in texts:
        current.clear()
        start = time.perf_counter()
        ask.answer_question(client, collection, text, guardrails=True, use_cache=True, max_attempts=1)
        repeats.append(time.perf_counter() - start)

    print(f"\nFIRST ASK, nothing cached: {len(firsts)} questions that reached the model (milliseconds)")
    print(f"   {'step':<40}{'mean':>8}{'p50':>8}{'p90':>8}{'p95':>8}{'p99':>8}{'max':>8}")
    report = {}
    for name, key in [("scope + fetch neighbours (local)", "scope_fetch"), ("question embedding (Google API)", "embed_api"),
                      ("vector search in Chroma (local)", "search"), ("answer generation (Google API)", "model"),
                      ("guardrail verification (local)", "verify"), ("prompt build + parsing (local)", "other"), ("END TO END", "total")]:
        report[key] = row(name, [r.get(key, 0.0) for r in firsts])
    share = statistics.median([r["model"] / r["total"] for r in firsts])
    print(f"   -> the model call is {share:.0%} of the median request")

    print(f"\nREPEAT of the same {len(repeats)} questions (answer and embedding cached; milliseconds)")
    print(f"   {'step':<40}{'mean':>8}{'p50':>8}{'p90':>8}{'p95':>8}{'p99':>8}{'max':>8}")
    report["repeat"] = row("END TO END, cached", repeats)

    t_in = [r["tokens_in"] for r in firsts]
    t_out = [r["tokens_out"] for r in firsts]
    cost = [r["cost"] for r in firsts]
    print(f"\nTOKENS AND COST per question that reaches the model")
    print(f"   {'':<40}{'mean':>10}{'p50':>10}{'p90':>10}{'p95':>10}{'max':>10}")
    for name, vals, fmt in [("input tokens", t_in, "{:10,.0f}"), ("output tokens (incl. thinking)", t_out, "{:10,.0f}"), ("cost, dollars", cost, "{:10.5f}")]:
        cells = [statistics.mean(vals), percentile(vals, 50), percentile(vals, 90), percentile(vals, 95), max(vals)]
        print(f"   {name:<40}" + "".join(fmt.format(c) for c in cells))
    print(f"   cost per 1,000 questions: ${statistics.mean(cost)*1000:.2f} (no caching)")
    print(f"   refused after the model was called: {sum(r['refused'] for r in firsts)} of {len(firsts)}")
    print(f"   skipped, never reached the model: {skipped}")
    if errors:
        print(f"   errors: {len(errors)}, first: {errors[0]}")

    out_path = Path("eval/results") / f"end-to-end-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(dict(n=len(firsts), steps=report, tokens_in=t_in, tokens_out=t_out, cost=cost, skipped=skipped,
                                        samples=[{k: r[k] for k in ("question", "total", "refused", "reason")} for r in firsts]), indent=2), encoding="utf-8")
    print(f"\nsaved {out_path}")
    for f in (ask.QUERY_CACHE, ask.ANSWER_CACHE):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
