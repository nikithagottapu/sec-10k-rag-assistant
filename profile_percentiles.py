"""Latency percentiles from many samples (profile_latency.py uses few samples, so its high percentiles
are only the slowest request). Run:  python profile_percentiles.py [--local 300] [--embedding 100]

  local retrieval   scope check + Chroma search + neighbour fetch, with the question embedding cached.
                    Uses no API calls, so many samples are free.
  embedding call    one Google embedding request per distinct question text (uses embedding quota).
The model call needs about 100 calls to give honest percentiles; run end-to-end separately when quota allows.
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
from google.genai import types

import ask

load_dotenv()


def percentile(values, p):
    """Nearest-rank percentile."""
    values = sorted(values)
    rank = max(1, -(-p * len(values) // 100))  # ceiling
    return values[int(rank) - 1]


def summarize(name, seconds):
    ms = [s * 1000 for s in seconds]
    row = dict(name=name, n=len(ms), mean=statistics.mean(ms), p50=percentile(ms, 50), p90=percentile(ms, 90),
               p95=percentile(ms, 95), p99=percentile(ms, 99), max=max(ms))
    print(f"{name:<44} n={row['n']:<4} mean {row['mean']:7.1f}  p50 {row['p50']:7.1f}  p90 {row['p90']:7.1f}  "
          f"p95 {row['p95']:7.1f}  p99 {row['p99']:7.1f}  max {row['max']:7.1f}  (ms)")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=int, default=300, help="retrieval samples (no API calls)")
    parser.add_argument("--embedding", type=int, default=100, help="embedding API samples")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)

    # Every evaluation question: their embeddings are already in the saved cache.
    pool = sorted({q["question"] for f in Path("eval").glob("questions*.json") for q in json.loads(f.read_text(encoding="utf-8"))})
    print(f"{len(pool)} distinct evaluation questions in the pool\n")

    rows = []
    # 1. local retrieval, embedding cached. The first pass over the pool warms everything and is discarded.
    for q in pool:
        try:
            ask.retrieve(collection, client, q)
        except LookupError:
            pass
    samples = []
    i = 0
    while len(samples) < args.local:
        q = pool[i % len(pool)]
        i += 1
        start = time.perf_counter()
        try:
            ask.retrieve(collection, client, q)
        except LookupError:  # a question about a year with no filing: the scope check alone
            pass
        samples.append(time.perf_counter() - start)
    rows.append(summarize("local retrieval (embedding cached)", samples))

    # 2. embedding API, one request per distinct text (a suffix makes each text new)
    if args.embedding:
        samples = []
        for k in range(args.embedding):
            text = f"{pool[k % len(pool)]} [{k}]"
            start = time.perf_counter()
            client.models.embed_content(
                model=ask.EMBEDDING_MODEL, contents=text,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=ask.EMBEDDING_DIMS),
            )
            samples.append(time.perf_counter() - start)
        rows.append(summarize("question embedding (Google API)", samples))

    out = Path("eval/results") / f"percentiles-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
