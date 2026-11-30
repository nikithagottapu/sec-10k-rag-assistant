"""Tests for the LangGraph agent (agent.py). No Google calls: the model is scripted, retrieval runs on
the real index. Question embedding is switched off, so retrieval uses the keyword fallback.
Run from anywhere:  python tests/test_agent.py
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import chromadb  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import agent  # noqa: E402
import api  # noqa: E402
import ask  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ((f"  [{detail}]") if detail and not ok else ""))


tmp = Path(tempfile.mkdtemp())
ask.CACHE_DIR = tmp
ask.ANSWER_CACHE = tmp / "answer_cache.json"
ask._answers = {}


def no_embedding(client, question):
    raise RuntimeError("embedding disabled in tests")


ask.embed_query = no_embedding  # retrieval falls back to keyword search, so no question is sent to Google

collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)
client = SimpleNamespace()  # never used: every model call below is scripted

COMPARE = "Compare Apple's and Microsoft's net income in their latest fiscal years."
SINGLE = "What were Apple's total net sales in the most recent fiscal year?"

log = {"answers": [], "complete": []}
script = {"decline": set(), "decompose": None, "synth": None, "rewrite": "still not helpful", "calc": json.dumps({"calculations": []})}


def quote_of(chunks):
    return chunks[0][1].split("\n\n", 1)[1][:80]


def fake_generate_answer(client, question, chunks, use_cache=True, max_attempts=5, guarded=False):
    log["answers"].append(question)
    ticker = chunks[0][2]["ticker"]
    if ticker in script["decline"] and not question.startswith("FIXED:"):
        return json.dumps({"answerable": False, "answer": "", "quotes": []})
    return json.dumps({"answerable": True, "answer": f"{ticker} reported its result for the year [{ticker} FY{chunks[0][2]['fiscal_year']} x].", "quotes": [quote_of(chunks)]})


def fake_complete(client, prompt, json_mode=True, use_cache=True, max_attempts=2, valid=None):
    if prompt.startswith("Split a question"):
        kind = "decompose"
        text = script["decompose"] if script["decompose"] is not None else json.dumps({"parts": [
            {"ticker": "AAPL", "fiscal_year": 2025, "question": "What was Apple's net income in fiscal 2025?"},
            {"ticker": "MSFT", "fiscal_year": 2026, "question": "What was Microsoft's net income in fiscal 2026?"}]})
    elif prompt.startswith("A search over"):
        kind, text = "rewrite", script["rewrite"]
    elif prompt.startswith("From the findings below"):
        kind, text = "calc", script["calc"]
    else:
        kind = "synth"
        log["synth_prompt"] = prompt
        quotes = re.findall(r"^  - (.+)$", prompt, re.M)[:2]
        text = script["synth"] if script["synth"] is not None else json.dumps({"answerable": True, "answer": "Both companies reported a result for the year.", "quotes": quotes})
    log["complete"].append(kind)
    return text, False, ask.MODEL


ask.generate_answer = fake_generate_answer
ask.complete = fake_complete


def run(question, **kw):
    log["answers"].clear(); log["complete"].clear()
    return agent.answer(client, collection, question, use_cache=False, **kw)


def reset():
    script.update(decline=set(), decompose=None, synth=None, rewrite="still not helpful", calc=json.dumps({"calculations": []}))


# ---------------------------------------------------------------- routing
out = run(SINGLE)
check("one company, one year: no agent, behaves like /ask", out["agent"]["used"] is False and not out["refused"] and log["complete"] == [] and len(log["answers"]) == 1)
out = run("Who is the chief executive officer of Nvidia?")
check("question naming no company: plain pipeline", out["agent"]["used"] is False)
out = run("What were Apple's net sales in fiscal 2012?")
check("no filing for that year: the plain pipeline's refusal comes through", out["refused"] and out["reason"] == "no_filing" and out["agent"]["used"] is False)

# ---------------------------------------------------------------- a comparison is split, answered and merged
reset()
out = run(COMPARE)
check("comparison: agent used, two parts", out["agent"]["used"] and len(out["agent"]["parts"]) == 2, str(out["agent"]))
check("  one decompose, two part answers, one synthesis", log["complete"] == ["decompose", "synth"] and len(log["answers"]) == 2, str(log))
check("  merged answer is not refused and carries verified quotes", not out["refused"] and len(out["quotes"]) >= 1, f"{out['reason']}")
check("  retrieval merges both companies' excerpts", {m["ticker"] for _, _, m in out["retrieval"]["chunks"]} == {"AAPL", "MSFT"})
check("  model call count = decompose + 2 parts + synthesis", out["agent"]["model_calls"] == 4, str(out["agent"]["model_calls"]))
check("  each part was scoped to exactly its own company", {p["ticker"] for p in out["agent"]["parts"]} == {"AAPL", "MSFT"})

# ---------------------------------------------------------------- decomposition output is checked
reset(); script["decompose"] = "this is not json"
out = run(COMPARE)
check("unreadable decomposition: falls back to narrowed copies of the question", not out["refused"] and len(out["agent"]["parts"]) == 2 and all("Answer only for" in p["question"] for p in out["agent"]["parts"]))
reset(); script["decompose"] = json.dumps({"parts": [{"ticker": "NVDA", "fiscal_year": 2025, "question": "x"}, {"ticker": "AAPL", "fiscal_year": 2025, "question": "What was Apple's net income in fiscal 2025?"}]})
out = run(COMPARE)
qs = {p["ticker"]: p["question"] for p in out["agent"]["parts"]}
check("a part for a company that is not in scope is ignored; the missing one is filled in", set(qs) == {"AAPL", "MSFT"} and "Answer only for" in qs["MSFT"] and "Answer only for" not in qs["AAPL"], str(qs))

# ---------------------------------------------------------------- weak parts: one retry, then partial answers
reset(); script["decline"] = {"MSFT"}
out = run(COMPARE)
msft = [p for p in out["agent"]["parts"] if p["ticker"] == "MSFT"][0]
check("a refused part is retried once with a rewritten question", msft["retried"] and log["complete"].count("rewrite") == 1 and len(log["answers"]) == 3, str(log))
check("  the retry did not help here (still declines), so the answer covers the other company", msft["refused"] and not out["refused"])

reset(); script["decline"] = {"MSFT"}; script["rewrite"] = "FIXED: Microsoft net income"  # the scripted model answers rewritten questions that start with FIXED:
out = run(COMPARE)
msft = [p for p in out["agent"]["parts"] if p["ticker"] == "MSFT"][0]
check("a retry that succeeds replaces the refusal", msft["retried"] and not msft["refused"] and not out["refused"])
script["rewrite"] = "still not helpful"

reset(); script["decline"] = {"AAPL", "MSFT"}
out = run(COMPARE)
check("every part refused: refusal, and no synthesis call", out["refused"] and "synth" not in log["complete"] and log["complete"].count("rewrite") == 2, str(log))
script["decline"] = set()

# ---------------------------------------------------------------- the merged answer is checked like any other
reset(); script["synth"] = json.dumps({"answerable": True, "answer": "Apple earned $999,999 million and Microsoft far less.", "quotes": ["quote not in the excerpts at all"]})
out = run(COMPARE)
check("a synthesis with an invented quote or figure is refused", out["refused"] and out["reason"] in ("unverified_quote", "ungrounded_number"), str(out["reason"]))
reset(); script["synth"] = "not json"
out = run(COMPARE)
check("unreadable synthesis, twice: bad_format refusal after exactly one retry", out["refused"] and out["reason"] == "bad_format" and log["complete"].count("synth") == 2, str(log))
reset(); script["synth"] = json.dumps({"answerable": False, "answer": "", "quotes": []})
out = run(COMPARE)
check("synthesis says it cannot answer: refused (model_declined)", out["refused"] and out["reason"] == "model_declined")
reset()

# ---------------------------------------------------------------- years: a trend question splits by fiscal year
out = run("How has Apple's net income changed over the years?")
check("trend question for one company: one part per stored fiscal year", out["agent"]["used"] and [p["fiscal_year"] for p in out["agent"]["parts"]] == [2023, 2024, 2025], str(out["agent"].get("parts")))

# ---------------------------------------------------------------- the calculator
import calculator  # noqa: E402

CONTEXT = "Total revenue | 331,839 | 281,724\nTotal net sales | 716,924 | 637,959\nEmployees 814,000 and 223,000"
calc = lambda *reqs: calculator.compute(list(reqs), CONTEXT)  # noqa: E731
r = calc({"op": "difference", "values": ["716,924", 331839], "label": "gap"})
check("calculator: difference is exact", r and r[0]["result"] == "385085" and r[0]["text"] == "gap: 716,924 - 331,839 = 385,085", str(r))
r = calc({"op": "sum", "values": [331839, 716924], "label": "both"})
check("calculator: sum", r and r[0]["result"] == "1048763", str(r))
r = calc({"op": "sum", "values": ["$716,924 million", "$331,839 million"], "label": "units written out"})
check("calculator: figures written with $ and a unit word are read (they must still match the excerpts exactly)", r and r[0]["result"] == "1048763", str(r))
check("calculator: a figure converted to other units ('$716.9 billion') is not in the excerpts, so it is refused",
      calc({"op": "sum", "values": ["$716.9 billion", "$331,839 million"]}) == [])
r = calc({"op": "percent_change", "values": [281724, 331839], "label": "growth"})
check("calculator: percent change to two decimals", r and r[0]["text"].endswith("= 17.79%"), str(r))
check("calculator: a figure that is not in the excerpts is refused", calc({"op": "difference", "values": [716924, 999999], "label": "x"}) == [])
check("calculator: unknown operation, wrong number of figures, junk and a zero base are dropped",
      calc({"op": "multiply", "values": [331839, 2]}, {"op": "difference", "values": [331839]}, {"op": "sum", "values": ["abc", 331839]},
           {"op": "percent_change", "values": [0, 331839]}, {"values": [1, 2]}, "junk") == [])
check("calculator: operands must match exactly (999,999 is refused even though 1,000,000 is in the excerpts)",
      calculator.compute([{"op": "difference", "values": [999999, 331839]}], CONTEXT + " 1,000,000") == [])
long_label = "difference between research and development expenses " * 5
r = calc({"op": "sum", "values": [814000, 223000], "label": long_label})
check("calculator: a long label is shortened between words, never inside one",
      r and len(r[0]["label"]) <= calculator.LABEL_LIMIT and long_label.startswith(r[0]["label"] + " "), str(r))
check("calculator: good requests survive next to bad ones", len(calc({"op": "sum", "values": [814000, 223000]}, {"op": "sum", "values": [1, 2]})) == 1)

# ---------------------------------------------------------------- the calculation step inside the agent
BY_HOW_MUCH = "Which had higher revenue in its latest fiscal year, Microsoft or Amazon, and by how much?"
ANSWER_KM = "Amazon reported total net sales of $716,924 million [AMZN FY2025] and Microsoft total revenue of $331,839 million [MSFT FY2026], a difference of $385.1 billion."
TWO_PARTS = json.dumps({"parts": [
    {"ticker": "MSFT", "fiscal_year": 2026, "question": "What was Microsoft's total revenue in fiscal 2026?"},
    {"ticker": "AMZN", "fiscal_year": 2025, "question": "What was Amazon's total net sales in fiscal 2025?"}]})

reset(); script["decompose"] = TWO_PARTS
script["synth"] = json.dumps({"answerable": True, "answer": ANSWER_KM, "quotes": ["placeholder"]})
out = run(BY_HOW_MUCH)
ctx = agent._join_context(out["retrieval"]["chunks"])
check("test precondition: both revenue figures are in the retrieved excerpts", "331,839" in ctx and "716,924" in ctx)

# the model's answer quotes real text and states the difference in billions
real_quotes = [line for line in ctx.split("\n") if "716,924" in line or "331,839" in line][:2]
script["synth"] = json.dumps({"answerable": True, "answer": ANSWER_KM, "quotes": real_quotes or ["x"]})

script["calc"] = json.dumps({"calculations": []})
out = run(BY_HOW_MUCH)
check("no calculation result: '$385.1 billion' is refused (the figure check compares in the answer's own units)",
      out["refused"] and out["reason"] == "ungrounded_number" and out["agent"]["calculations"] == [], str(out["reason"]))

script["calc"] = json.dumps({"calculations": [{"op": "difference", "values": [716924, 331839], "label": "Amazon minus Microsoft"}]})
out = run(BY_HOW_MUCH)
check("with the calculator's result the same answer is accepted", not out["refused"], str(out["reason"]))
check("  the step runs for a question that asks for arithmetic: one extra call", log["complete"] == ["decompose", "calc", "synth"], str(log["complete"]))
check("  the result is computed by code and shown to the model", out["agent"]["calculations"] == ["Amazon minus Microsoft: 716,924 - 331,839 = 385,085"] and "385,085" in log["synth_prompt"], str(out["agent"]["calculations"]))
check("  the model call count includes it", out["agent"]["model_calls"] == 5, str(out["agent"]["model_calls"]))

script["calc"] = json.dumps({"calculations": [{"op": "difference", "values": [716924, 999999], "label": "invented"}]})
out = run(BY_HOW_MUCH)
check("a calculation with a figure that is not in the filings is dropped (so the answer is refused)", out["agent"]["calculations"] == [] and out["refused"])

reset()
out = run(COMPARE)
check("a question with no arithmetic skips the calculation step", "calc" not in log["complete"] and out["agent"]["calculations"] == [])

# ---------------------------------------------------------------- the API flag
api_calls = []
real_agent_answer = agent.answer
agent.answer = lambda *a, **k: api_calls.append(1) or real_agent_answer(*a, **k)
with TestClient(api.app) as c:
    r = c.post("/ask", json={"question": SINGLE})
    check("API: agent is off by default (no agent block, agent.answer not called)", r.status_code == 200 and r.json()["agent"] is None and not api_calls, str(r.status_code))
    r = c.post("/ask", json={"question": COMPARE, "agent": True, "use_cache": False})
    j = r.json()
    check("API: agent=true returns the agent block", r.status_code == 200 and j["agent"] and j["agent"]["used"] and len(j["agent"]["parts"]) == 2 and not j["refused"], str(r.text[:200]))
agent.answer = real_agent_answer

print("\n%s" % ("all passed" if not failures else f"{failures} FAILED"))
sys.exit(1 if failures else 0)
