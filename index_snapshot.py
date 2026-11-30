"""Save the search index to two small files kept in git, and rebuild it from them without any Google calls.
CI and fresh clones use this, because data/ (the Chroma index and the caches) is not in the repository.

    python index_snapshot.py export    # after the index changes: data/ -> snapshot/
    python index_snapshot.py build     # on a fresh clone:        snapshot/ -> data/
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import chromadb
import numpy as np

import ask

SNAPSHOT_DIR = Path("snapshot")
RECORDS = SNAPSHOT_DIR / "index.json.gz"
VECTORS = SNAPSHOT_DIR / "vectors.npz"
BATCH = 500
# Questions whose embeddings the offline API tests need, so that they never have to call Google.
TEST_QUESTIONS = [
    "What were Apple's total net sales in the most recent fiscal year?",
    "Who is the chief executive officer of Nvidia?",
]


def _query_key(question):
    return f"{ask.EMBEDDING_MODEL}|{ask.EMBEDDING_DIMS}|{question}"


def export():
    collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)
    found = collection.get(include=["documents", "metadatas", "embeddings"])
    order = sorted(range(len(found["ids"])), key=lambda i: found["ids"][i])
    cache = json.loads(ask.QUERY_CACHE.read_text())
    keys = [_query_key(q) for q in TEST_QUESTIONS]

    records = {
        "collection_metadata": collection.metadata,
        "index_version": ask.index_version(),
        "ids": [found["ids"][i] for i in order],
        "documents": [found["documents"][i] for i in order],
        "metadatas": [found["metadatas"][i] for i in order],
        "query_keys": keys,
    }
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    # mtime=0 so that exporting an unchanged index gives an identical file
    RECORDS.write_bytes(gzip.compress(json.dumps(records).encode("utf-8"), mtime=0))
    np.savez_compressed(
        VECTORS,
        chunks=np.asarray([found["embeddings"][i] for i in order], dtype=np.float32),
        queries=np.asarray([cache[k] for k in keys], dtype=np.float32),
    )
    print(f"exported {len(order)} chunks to {SNAPSHOT_DIR}/")


def build():
    if Path(ask.CHROMA_DIR).exists():
        sys.exit(f"{ask.CHROMA_DIR} already exists; it is left untouched. Remove it first to rebuild.")
    records = json.loads(gzip.decompress(RECORDS.read_bytes()))
    vectors = np.load(VECTORS)

    client = chromadb.PersistentClient(path=ask.CHROMA_DIR)
    collection = client.create_collection(ask.COLLECTION, metadata=records["collection_metadata"])
    chunks = vectors["chunks"]
    for start in range(0, len(records["ids"]), BATCH):
        part = slice(start, start + BATCH)
        collection.add(
            ids=records["ids"][part],
            documents=records["documents"][part],
            metadatas=records["metadatas"][part],
            embeddings=chunks[part],
        )
    ask.INDEX_VERSION_FILE.write_text(records["index_version"])

    cache = json.loads(ask.QUERY_CACHE.read_text()) if ask.QUERY_CACHE.exists() else {}
    for key, vector in zip(records["query_keys"], vectors["queries"]):
        cache.setdefault(key, vector.tolist())
    ask.QUERY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ask.QUERY_CACHE.write_text(json.dumps(cache))
    print(f"built {ask.CHROMA_DIR} with {collection.count()} chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "build"])
    {"export": export, "build": build}[parser.parse_args().command]()
