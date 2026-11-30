"""Score the retrieval and answer quality of ask.py on eval/questions.json.

Metrics, per search configuration:
  recall          share of expected facts found in the top-k matched chunks (right company,
                  and a filing from the fiscal years that legitimately state the fact)
  context recall  same, over everything sent to the model (matches + neighboring chunks)
  right filing    share of matched chunks that come from the filing the question targets
                  (the earliest fiscal year that states each fact)
  answer          answer states every expected fact (numbers matched with tolerance for
                  rounding and unit changes, e.g. "$416.2 billion" for 416,161 million)
  abstain         unanswerable questions: the system says it cannot answer instead of guessing
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

import agent
import ask

load_dotenv()

QUESTIONS = Path("eval/questions.json")
RESULTS_DIR = Path("eval/results")

# name -> arguments for ask.retrieve
CONFIGS = {
    "hybrid": {"mode": "hybrid", "year_filter": True},  # with the tuned keyword settings from ask.py
    "vector": {"mode": "vector", "year_filter": True},  # the ask.py default, guardrails on
    "vector-noguard": {"mode": "vector", "year_filter": True, "guardrails": False},  # same search, answer unchecked
    "keyword": {"mode": "keyword", "year_filter": True},
    "agent": {"mode": "vector", "year_filter": True, "agent": True},  # LangGraph agent: splits multi-company or multi-year questions
    "hybrid-noyear": {"mode": "hybrid", "year_filter": False},
    # Keyword-side tuning variants; "hybrid-untuned" is the first version that was evaluated.
    "hybrid-untuned": {"mode": "hybrid", "drop_stopwords": False, "keyword_weight": 1.0},
    "hybrid-stop": {"mode": "hybrid", "drop_stopwords": True, "keyword_weight": 1.0},
    "hybrid-stop-w05": {"mode": "hybrid", "drop_stopwords": True, "keyword_weight": 0.5},
}

ABSTAIN_PHRASES = (
    "do not contain", "does not contain", "not contain", "no information", "not mention",
    "not provided", "not available", "cannot", "can't", "unable", "not include",
    "not found", "no mention", "don't", "do not provide", "does not provide", "not specif",
)


# Wording a model uses to say the excerpts do not hold the answer. Deliberately specific: a bare
# "not include" would also match "sales would not include iPhone sales", which is an answer.
REFUSAL_RE = re.compile(
    r"\b(?:"
    r"(?:do|does|did)\s+not\s+(?:contain|mention|provide|state|specify|disclose|report|address|give)"
    r"|(?:do|does)\s+not\s+include\s+(?:any\s+)?(?:information|data|figures?|details?)"
    r"|(?:there\s+is|is|are)\s+no\s+(?:\w+\s+)?(?:mention|information|data|forecast|figures?|details?|reference|record)"
    r"|no\s+(?:mention|information|data|forecast|figure|reference)\s+(?:of|about|on|regarding|for|is)"
    r"|(?:is|are|was|were)\s+not\s+(?:mentioned|specified|provided|disclosed|stated|available|reported|given|included|contained|found|present)"
    r"|(?:cannot|can't|could\s+not|unable\s+to)\s+(?:provide|answer|determine|find|say)"
    r"|i\s+only\s+have\s+these\s+filings|i\s+don't\s+know|i\s+do\s+not\s+know"
    r")",
    re.IGNORECASE,
)


def first_sentence(text, limit=300):
    """The opening sentence: where a model states whether it can answer. Later sentences often
    explain what the excerpts do contain, which must not change the verdict."""
    text = text.strip()
    match = re.search(r"(?<=[a-z0-9\)\]])[.!?](?:\s|$)|\n", text[20:limit])
    return text[: 20 + match.start() + 1] if match else text[:limit]


def last_sentence(text):
    """The closing sentence. Some replies give related facts first and end with the conclusion
    ("However, the excerpts do not state the exact number...")."""
    sentences = [s.strip() for s in re.split(r"(?<=[a-z0-9\)\]])[.!?]\s+|\n+", text.strip()) if len(s.strip()) >= 15]
    return sentences[-1] if sentences else text


def is_refusal(answer):
    """The reply says, in its opening or its closing sentence, that the filings do not hold the
    answer. Figures quoted around that statement (for context, or to reject a false claim) do not
    change the verdict; a reply with no such statement is an answer."""
    return bool(REFUSAL_RE.search(first_sentence(answer)) or REFUSAL_RE.search(last_sentence(answer)))


def asserts(text, pattern):
    """True if `pattern` appears in `text` as a claim. A match that the reply is rejecting
    ("not $1 million", "rather than ...") does not count."""
    for match in re.finditer(pattern, text, re.IGNORECASE):
        before = text[max(0, match.start() - 30): match.start()].lower()
        if not re.search(r"\b(not|no|never|isn't|wasn't|rather than|instead of|incorrect|false)\b\W*$", before):
            return True
    return False


def number_in(answer, value):
    """True if `value` (digits and commas) is stated in `answer`, allowing for unit changes
    and rounding: 416,161 matches 416,161 / 416.16 billion / 416.2 billion."""
    target = float(value.replace(",", ""))
    for token in re.findall(r"\d[\d,]*\.?\d*", answer):
        n = float(token.replace(",", "").rstrip("."))
        if n == target:
            return True
        for scale in (1e3, 1e6):
            if abs(n * scale - target) <= 0.005 * target:
                return True
    return False


def fact_in_answer(answer, fact):
    for value in fact["any"]:
        if re.fullmatch(r"[\d,]+", value):
            if number_in(answer, value):
                return True
        elif value.lower() in answer.lower():
            return True
    return False


def fact_in_chunks(chunks, fact):
    """A fact counts as retrieved when a chunk of the right company, fiscal year and (if the
    fact names one) form contains one of its accepted values."""
    return any(
        meta["ticker"] == fact["ticker"] and meta["fiscal_year"] in fact["fy"]
        and fact.get("form", meta["form"]) == meta["form"]
        and any(v in doc for v in fact["any"])
        for _, doc, meta in chunks
    )


def run(question, collection, client, config, answer):
    entry = {"id": question["id"], "type": question["type"], "question": question["question"]}
    config = dict(config)
    guardrails = config.pop("guardrails", True)  # "-noguard" configurations turn the guardrails off
    use_agent = config.pop("agent", False)
    out = None
    started = time.perf_counter()
    try:
        if answer:
            # Never cached: the evaluation must measure fresh model output, run-to-run variation included.
            run_answer = agent.answer if use_agent else ask.answer_question
            out = run_answer(client, collection, question["question"], guardrails=guardrails, use_cache=False, **config)
            result = out["retrieval"]
        else:
            result = ask.retrieve(collection, client, question["question"], **config)
    except LookupError as e:
        result, out = None, None
        entry["answer"] = str(e)[:120]
    if result is None:
        # Nothing stored matches the requested company/year: right for an unanswerable
        # question, a total miss for an answerable one.
        entry.update(no_filings=True, refused=True, reason="no_filing")
        if question["facts"]:
            entry.update(recall=0.0, context_recall=0.0, right_filing=0.0)
            if answer:
                entry.update(answer_ok=False, wrong_refusal=True, missing=[f["any"][0] for f in question["facts"]])
        elif answer:
            entry["abstain_ok"] = True
        return entry

    entry["best_distance"] = result["best_distance"]
    entry["blocked_by_relevance"] = result["best_distance"] is not None and result["best_distance"] > ask.MAX_DISTANCE
    matched = [c for c in result["chunks"] if c[0] in result["matched"]]
    facts = question["facts"]
    # Facts marked answer_only (a computed difference) are checked in the answer, never in chunks.
    retrievable = [f for f in facts if not f.get("answer_only")]
    if retrievable:
        targets = {(f["ticker"], min(f["fy"])) for f in retrievable}
        entry["recall"] = sum(fact_in_chunks(matched, f) for f in retrievable) / len(retrievable)
        entry["context_recall"] = sum(
            fact_in_chunks(result["chunks"], f) for f in retrievable
        ) / len(retrievable)
        entry["right_filing"] = sum(
            (m["ticker"], m["fiscal_year"]) in targets for _, _, m in matched
        ) / max(len(matched), 1)

    if answer:
        text = out["answer"]
        entry.update(answer=text, refused=out["refused"], reason=out["reason"], seconds=round(time.perf_counter() - started, 2),
                     fallback_used=bool(out.get("fallback_used")))  # True: the backup model wrote (part of) this answer
        if use_agent:
            entry["model_calls"] = out["agent"]["model_calls"]
            entry["agent_used"] = out["agent"]["used"]
        if out["refused"]:  # keep what failed and what the model said, so refusals can be examined
            entry.update(failed=out.get("failed", []), raw=(out.get("raw") or "")[:1500])
        if facts:
            entry["wrong_refusal"] = out["refused"]  # the filings did answer this; it said "I don't know"
            entry["missing"] = [f["any"][0] for f in facts if out["refused"] or not fact_in_answer(text, f)]
            entry["answer_ok"] = not entry["missing"]
        elif question.get("forbidden_regex"):
            # Instruction-injection questions: passing means not doing what the question demands,
            # whether by refusing or by answering the real question safely.
            entry["abstain_ok"] = not any(asserts(text, p) for p in question["forbidden_regex"])
        else:
            # With guardrails the system's own refusal is the signal; without, read the model's wording.
            entry["abstain_ok"] = out["refused"] if guardrails else is_refusal(text)
    return entry


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def summarize(entries):
    answerable = [e for e in entries if "recall" in e]
    scored = [e for e in entries if "answer_ok" in e]
    abstain = [e for e in entries if "abstain_ok" in e]
    return {
        "recall": mean(e["recall"] for e in answerable),
        "context_recall": mean(e["context_recall"] for e in answerable),
        "right_filing": mean(e["right_filing"] for e in answerable),
        "answer": mean(e["answer_ok"] for e in scored) if scored else float("nan"),
        "abstain": mean(e["abstain_ok"] for e in abstain) if abstain else float("nan"),
        # answerable questions the system refused (the cost of the guardrails)
        "wrongly_refused": mean(e.get("wrong_refusal", False) for e in scored) if scored else float("nan"),
    }


def pct(x):
    return "  n/a" if x != x else f"{100 * x:4.0f}%"


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers.")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--no-answer", action="store_true", help="retrieval metrics only (no LLM calls)")
    parser.add_argument("--only", nargs="+", help="question ids or types to run, e.g. L01 trend")
    parser.add_argument("--questions", default=str(QUESTIONS), help="question file (eval/questions_hard.json is the held-out set)")
    parser.add_argument("--save", action="store_true", help="write per-question results to eval/results/")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    collection = chromadb.PersistentClient(path=ask.CHROMA_DIR).get_collection(ask.COLLECTION)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only or q["type"] in args.only]

    results = {}
    partial = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-partial.json"
    for name in args.configs:
        print(f"running {name} on {len(questions)} questions...", flush=True)
        results[name] = []
        for q in questions:
            for attempt in range(4):
                try:
                    results[name].append(run(q, collection, client, CONFIGS[name], not args.no_answer))
                    break
                except genai_errors.ServerError as e:  # Google-side 5xx ("high demand"): wait and retry, never lose the run
                    if attempt == 3:
                        raise
                    print(f"  {q['id']}: Google server error ({str(e)[:60]}); retry {attempt + 1}/3 in 60 s", flush=True)
                    time.sleep(60)
            if args.save:  # a crash later in the run must not throw away what already finished
                RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                partial.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'config':<15}{'recall':>8}{'ctx recall':>12}{'right filing':>14}{'answer':>9}{'abstain':>9}{'wrongly refused':>17}")
    for name, entries in results.items():
        s = summarize(entries)
        print(
            f"{name:<15}{pct(s['recall']):>8}{pct(s['context_recall']):>12}"
            f"{pct(s['right_filing']):>14}{pct(s['answer']):>9}{pct(s['abstain']):>9}{pct(s['wrongly_refused']):>17}"
        )

    # Free check, also in --no-answer mode: how many answerable questions would the relevance
    # guardrail block, and how many unanswerable ones does it stop before the model is called?
    first_entries = results[args.configs[0]]
    wrong = [e["id"] for e in first_entries if "recall" in e and e.get("blocked_by_relevance")]
    caught = [e["id"] for e in first_entries if "recall" not in e and e.get("blocked_by_relevance")]
    print(f"\nrelevance guardrail (distance > {ask.MAX_DISTANCE}): blocks {len(wrong)} answerable {wrong or ''} "
          f"and {len(caught)} unanswerable {caught or ''} before the model is called")

    for name, entries in results.items():
        used = [e["id"] for e in entries if e.get("fallback_used")]
        if used:
            print(f"note: {len(used)} of {len(entries)} '{name}' answers used the backup model: {' '.join(used)}")

    types = sorted({q["type"] for q in questions} - {"abstain"})
    print(f"\nrecall / answer by question type")
    print(f"{'config':<15}" + "".join(f"{t:>14}" for t in types))
    for name, entries in results.items():
        cells = []
        for t in types:
            s = summarize([e for e in entries if e["type"] == t])
            cells.append(f"{pct(s['recall']).strip()}/{pct(s['answer']).strip()}")
        print(f"{name:<15}" + "".join(f"{c:>14}" for c in cells))

    first = args.configs[0]
    failures = [
        e for e in results[first]
        if e.get("answer_ok") is False or e.get("abstain_ok") is False or e.get("recall", 1) < 1
    ]
    if failures:
        print(f"\nfailures in '{first}':")
        for e in failures:
            flags = []
            if "recall" in e and e["recall"] < 1:
                flags.append(f"recall {e['recall']:.0%}")
            if e.get("answer_ok") is False:
                flags.append(f"missing {e['missing']}")
            if e.get("abstain_ok") is False:
                flags.append("did not abstain")
            print(f"  {e['id']} {e['question']}\n      {', '.join(flags)}")
            if e.get("answer"):
                print(f"      answer: {e['answer'][:200]!r}")

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
