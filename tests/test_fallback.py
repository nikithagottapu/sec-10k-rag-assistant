"""Tests for the two fallbacks: the backup answer model and keyword search when embedding fails.
No network: a fake client plays Google. Run from the project folder: python tests/test_fallback.py"""
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ask  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ((" -> " + detail) if detail and not ok else ""))


class FakeClient:
    """behaviour maps a model name to 'ok' or an error message; calls records every request."""

    def __init__(self, behaviour):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)
        self.behaviour = behaviour

    def _generate(self, model, contents, **kw):
        self.calls.append(model)
        what = self.behaviour[model]
        if what != "ok":
            raise RuntimeError(what)
        return SimpleNamespace(text=f" answer from {model} ")


sleeps = []
ask.time.sleep = sleeps.append  # never really wait
ask.build_prompt = lambda *a, **k: "prompt"
ask.MODEL, ask.FALLBACK_MODEL = "main", "backup"


def fresh():
    ask.ANSWER_CACHE = Path(tempfile.mkdtemp()) / "answers.json"
    ask._answers = None
    sleeps.clear()


def ask_once(client, **kw):
    text = ask.generate_answer(client, "q", [], max_attempts=kw.pop("max_attempts", 2), **kw)
    return text, ask._used.model


fresh()
c = FakeClient({"main": "ok", "backup": "ok"})
text, used = ask_once(c)
check("main model healthy: it answers and the backup is never called", text == "answer from main" and used == "main" and c.calls == ["main"])
text, used = ask_once(c)
check("  its answer is cached (second ask makes no call)", c.calls == ["main"] and used == "main")

fresh()
c = FakeClient({"main": "503 UNAVAILABLE", "backup": "ok"})
text, used = ask_once(c)
check("main model down (503): the backup answers", text == "answer from backup" and used == "backup", f"{text!r} {used}")
check("  main got one quick retry, then the backup was asked", c.calls == ["main", "main", "backup"], str(c.calls))
check("  the backup answer is NOT cached", ask._answer_cache() == {})
text, used = ask_once(c)
check("  next ask tries the main model again", c.calls[3] == "main", str(c.calls))

fresh()
c = FakeClient({"main": "429 RESOURCE_EXHAUSTED", "backup": "ok"})
text, used = ask_once(c)
check("main model over quota (429): straight to the backup, no 30 s sleep", used == "backup" and c.calls == ["main", "backup"] and not sleeps, f"{c.calls} {sleeps}")

fresh()
c = FakeClient({"main": "503 UNAVAILABLE", "backup": "503 UNAVAILABLE"})
try:
    ask_once(c)
    raised = False
except RuntimeError:
    raised = True
check("both models down: the error is raised for the API to turn into a 503/502", raised and c.calls.count("backup") == 2, str(c.calls))

fresh()
ask.FALLBACK_MODEL = ""
c = FakeClient({"main": "503 UNAVAILABLE", "backup": "ok"})
try:
    ask_once(c)
    raised = False
except RuntimeError:
    raised = True
check("no backup configured: behaves as before (retries, then raises)", raised and c.calls == ["main", "main"] and sleeps == [2], f"{c.calls} {sleeps}")

fresh()
ask.FALLBACK_MODEL = "main"
c = FakeClient({"main": "503 UNAVAILABLE"})
try:
    ask_once(c)
except RuntimeError:
    pass
check("backup equal to main is ignored (no duplicate attempts)", c.calls == ["main", "main"], str(c.calls))

# ---------------------------------------------------------------- embedding fails -> BM25
import chromadb  # noqa: E402

collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)
ask.QUERY_CACHE = Path(tempfile.mkdtemp()) / "q.json"  # keep the real question cache untouched
ask._query_vectors = None


class EmbedClient:
    def __init__(self, working):
        self.models = SimpleNamespace(embed_content=self._embed)
        self.working = working

    def _embed(self, **kw):
        if not self.working:
            raise RuntimeError("503 UNAVAILABLE embedding service down")
        rng = random.Random(1)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[rng.random() for _ in range(ask.EMBEDDING_DIMS)])])


Q = "What was Apple total net sales in fiscal 2025?"
r = ask.retrieve(collection, EmbedClient(working=True), Q)
check("embedding works: vector search, no fallback flag", not r["keyword_fallback"] and r["best_distance"] is not None)

ask._query_vectors = {}
r = ask.retrieve(collection, EmbedClient(working=False), Q)
check("embedding down: retrieval still returns chunks", len(r["chunks"]) > 0 and len(r["matched"]) > 0)
check("  they come from the right company (Apple)", all(m["ticker"] == "AAPL" for _, _, m in r["chunks"]), str({m["ticker"] for _, _, m in r["chunks"]}))
check("  flagged as keyword fallback, found by keyword only", r["keyword_fallback"] and all(v == {"keyword"} for v in r["sources"].values()))
check("  no vector distance exists", r["best_distance"] is None)

ask._used.keyword_fallback = True
ask.retrieve(collection, EmbedClient(working=True), Q)
check("  the flag resets on the next healthy request", ask._used.keyword_fallback is False)

called = []
ask.generate_answer = lambda *a, **k: called.append(1) or json.dumps({"answerable": False, "answer": "", "quotes": []})
ask._query_vectors = {}
out = ask.answer_question(EmbedClient(working=False), collection, Q)
check("answer_question with embedding down: model is called and the result is flagged", out["search_fallback"] and called, str(out["reason"]))

called.clear()
out = ask.answer_question(EmbedClient(working=False), collection, "zzqxv plorbnak wuthering")
check("  keyword search finds nothing -> refused low_relevance, model not called", out["refused"] and out["reason"] == "low_relevance" and not called, str(out["reason"]))

out = ask.answer_question(EmbedClient(working=True), collection, Q)
check("  healthy embedding: not flagged", out["search_fallback"] is False)

print("\n%s" % ("all passed" if not failures else f"{failures} FAILED"))
sys.exit(1 if failures else 0)
