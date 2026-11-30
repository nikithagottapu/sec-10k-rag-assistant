"""Bring the Chroma index in line with the chunk files.

For every company-year-form (e.g. AAPL 10-K FY2025) the newest chunk file is the truth:
  - chunks whose text is unchanged keep their stored embedding (no API call),
  - new or changed chunks are embedded,
  - stored chunks that are no longer in the file, or that belong to an older filing of the
    same company-year, are deleted.
Finally an index version is written so caches built on the index know when it changed.
"""
import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

CHUNKS_DIR = Path("data/chunks")
CHROMA_DIR = "data/chroma"
COLLECTION = "filings"
INDEX_VERSION_FILE = Path("data/index_version.txt")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIMS = 768
BATCH_SIZE = 20  # 50 chunks (~50k tokens) in one request hit 429 RESOURCE_EXHAUSTED
# Stay under the per-minute token quota; tokens are estimated at ~4 characters each.
TOKENS_PER_MINUTE = 20_000
RATE_LIMIT_WAIT_SECONDS = 30

_sent = []  # (timestamp, estimated tokens) for requests in the last minute


def wait_for_budget(tokens):
    """Sleep until sending `tokens` more would stay within TOKENS_PER_MINUTE."""
    while True:
        now = time.time()
        _sent[:] = [(t, n) for t, n in _sent if now - t < 60]
        if sum(n for _, n in _sent) + tokens <= TOKENS_PER_MINUTE or not _sent:
            _sent.append((now, tokens))
            return
        time.sleep(max(_sent[0][0] + 60 - now, 1))


def embed(client, texts, task_type):
    """Embed a batch of texts, pacing by tokens and retrying on API errors."""
    wait_for_budget(sum(len(t) for t in texts) // 4)
    for attempt in range(6):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=EMBEDDING_DIMS
                ),
            )
            return [e.values for e in result.embeddings]
        except Exception as e:
            if attempt == 5:
                raise
            wait = RATE_LIMIT_WAIT_SECONDS if "429" in str(e) else 2 ** (attempt + 1)
            print(f"  embed failed ({type(e).__name__}), retrying in {wait}s", flush=True)
            time.sleep(wait)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def metadata(record):
    keys = ("ticker", "form", "fiscal_year", "filing_date", "section", "position")
    return {**{k: record[k] for k in keys}, "text_hash": text_hash(record["text"])}


def load_newest_filings(chunks_dir):
    """One record list per (ticker, form, fiscal year): the file with the newest filing date."""
    best = {}
    for path in sorted(Path(chunks_dir).glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        first = records[0]
        key = (first["ticker"], first["form"], first["fiscal_year"])
        if key not in best or first["filing_date"] > best[key][0]["filing_date"]:
            best[key] = records
    return best


def plan_filing(collection, key, records):
    """Compare one filing's chunk file with what is stored for that company-year-form."""
    ticker, form, fiscal_year = key
    stored = collection.get(
        where={"$and": [{"ticker": ticker}, {"form": form}, {"fiscal_year": fiscal_year}]},
        include=["documents"],
    )
    stored_text = dict(zip(stored["ids"], stored["documents"]))
    wanted = {r["id"]: r for r in records}

    delete = [i for i in stored_text if i not in wanted]
    unchanged = [r for r in records if r["id"] in stored_text and text_hash(stored_text[r["id"]]) == text_hash(r["text"])]
    unchanged_ids = {r["id"] for r in unchanged}
    to_embed = [r for r in records if r["id"] not in unchanged_ids]
    return {"delete": delete, "unchanged": unchanged, "embed": to_embed}


def index_version(collection):
    """A fingerprint of everything searchable: chunk ids, their text hashes, and the embedding setup."""
    metas = collection.get(include=["metadatas"])
    digest = hashlib.sha256(f"{EMBEDDING_MODEL}|{EMBEDDING_DIMS}".encode())
    for cid, meta in sorted(zip(metas["ids"], metas["metadatas"])):
        digest.update(f"{cid}|{meta.get('text_hash', '')}".encode())
    return digest.hexdigest()[:16]


def ingest(collection, filings, embed_fn, dry_run=False, log=print):
    """Apply the plan for every filing. `embed_fn(texts)` returns one vector per text."""
    totals = defaultdict(int)
    for key in sorted(filings):
        plan = plan_filing(collection, key, filings[key])
        label = f"{key[0]} {key[1]} FY{key[2]}"
        log(f"{label}: {len(plan['unchanged'])} unchanged, {len(plan['embed'])} to embed, {len(plan['delete'])} to delete")
        for name in ("unchanged", "embed", "delete"):
            totals[name] += len(plan[name])
        if dry_run:
            continue

        if plan["delete"]:
            collection.delete(ids=plan["delete"])
        if plan["unchanged"]:  # refresh metadata, keep the stored embedding
            ids = [r["id"] for r in plan["unchanged"]]
            stored = collection.get(ids=ids, include=["embeddings"])
            vectors = dict(zip(stored["ids"], stored["embeddings"]))
            collection.upsert(
                ids=ids,
                embeddings=[vectors[i] for i in ids],
                documents=[r["text"] for r in plan["unchanged"]],
                metadatas=[metadata(r) for r in plan["unchanged"]],
            )
        todo = plan["embed"]
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i : i + BATCH_SIZE]
            collection.upsert(
                ids=[r["id"] for r in batch],
                embeddings=embed_fn([r["text"] for r in batch]),
                documents=[r["text"] for r in batch],
                metadatas=[metadata(r) for r in batch],
            )
            log(f"  embedded {i + len(batch)}/{len(todo)}")

    if not dry_run:
        INDEX_VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        INDEX_VERSION_FILE.write_text(index_version(collection))
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description="Sync the Chroma index with the chunk files.")
    parser.add_argument("--dry-run", action="store_true", help="show what would change, change nothing")
    args = parser.parse_args()

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}  # cosine: embeddings below 3072 dims are not normalized
    )
    totals = ingest(
        collection,
        load_newest_filings(CHUNKS_DIR),
        lambda texts: embed(client, texts, "RETRIEVAL_DOCUMENT"),
        dry_run=args.dry_run,
    )
    verb = "would change" if args.dry_run else "done"
    print(f"{verb}: {totals}; collection holds {collection.count()} chunks; index version {index_version(collection)}")


if __name__ == "__main__":
    main()
