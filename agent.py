"""Optional agent path for questions that span several companies or fiscal years (LangGraph).

The plain pipeline (ask.answer_question) stays the default and is used here as a building block, so
every part is still scope-checked, relevance-checked, answered as JSON and verified against the
filings. The graph:

    route -> plain                       one company and year: no agent, same as /ask
          -> decompose -> answer_part x N (in parallel; one retry with a rewritten query if refused)
                       -> calculate       exact differences, sums, % changes (calculator.py), only if asked for
                       -> synthesize      merge the verified parts, then verify the merged answer

A multi-part question costs about N + 2 model calls instead of 1, so it is opt-in (agent=true).
"""
import json
import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

import ask
import calculator
import guardrails as G

MAX_PARTS = 6  # more company-years than this: not worth splitting, use the plain pipeline
MAX_CONCURRENCY = 3  # parallel sub-questions; low on purpose, the free tier has a per-minute limit
RETRY_REASONS = {"low_relevance", "model_declined", "no_evidence", "unverified_quote"}  # a rewritten query might fix these

DECOMPOSE_PROMPT = """Split a question about SEC 10-K filings into one self-contained question for each company and fiscal year listed below. Each sub-question must ask about exactly one company and one fiscal year, name the measure the original question is about, and be answerable on its own.

Reply with one JSON object and nothing else:
{{"parts": [{{"ticker": "AAPL", "fiscal_year": 2025, "question": "..."}}]}}

Filings in scope:
{filings}

Original question: {question}"""

REWRITE_PROMPT = """A search over SEC 10-K filings found nothing that answers this question. Rewrite it so a search finds the passage: use the line-item names annual reports use (for example "net sales", "total revenue", "net income", "number of employees"), keep the same company and fiscal year, and add nothing new. Reply with the rewritten question only.

Question: {question}"""

CALC_PROMPT = """From the findings below, list the calculations needed to answer the question: a difference (first figure minus second), a sum, or a percentage change from the first figure to the second. Use ONLY figures that appear in the findings, written exactly as they appear there (same units, for example millions). If the question needs no calculation, reply with an empty list.

Reply with one JSON object and nothing else:
{{"calculations": [{{"op": "difference" or "sum" or "percent_change", "values": [number, number], "label": "short description"}}]}}

Findings:
{findings}

Question: {question}"""

# Questions that may need arithmetic; the calculation step is skipped (no extra model call) for the rest.
NEEDS_CALC = re.compile(
    r"\b(by how (much|many)|difference|combined|total|sum|grow|growth|change[ds]?|increase[ds]?|decrease[ds]?"
    r"|percent|percentage|higher|lower|more than|less than|larger|smaller|ratio|gap)\b", re.I)

SYNTHESIS_PROMPT = """You combine verified findings from SEC 10-K filings into one answer. Use ONLY the findings below; never add a figure, reason or fact they do not state. A wrong answer is worse than no answer.

Reply with one JSON object and nothing else:
{{"answerable": true or false, "answer": "...", "quotes": ["...", "..."]}}

Rules
- answerable is true only if the findings let you answer the question. If a company or year has no finding, say plainly that it could not be answered for that company or year, and answer only the rest.
- quotes: copy 1 to 4 of the quotes below exactly, character for character. Do not write new ones.
- answer: a clear, well-explained reply written for a person, in short paragraphs. Compare the companies or years side by side (a short bullet list is fine), then explain the difference using the reasons the findings give. State the company and fiscal year of every figure, keep the figures exactly as written with their units, and keep the citations in square brackets (for example [AAPL FY2025 Item 7]). Never write "the findings", "according to the findings" or "mentioned in the findings"; say "Apple reported" instead. Never correct yourself inside the answer.
- If the question asks for a difference, total, change or growth ("by how much", "by how many", "combined"), give the result clearly: that is what the reader asked for. Use the calculated results below when they are given; otherwise calculate it from the figures you state. A difference, total or percentage is allowed only if you also state the figures it was calculated from, and those figures come from the findings.

{calculated}Findings:
{findings}

Question: {question}"""


class State(TypedDict, total=False):
    question: str
    groups: list  # (ticker, fiscal_year) pairs when the question will be split
    parts: list
    results: Annotated[list, operator.add]  # one record per sub-question, added in parallel
    calcs: list  # calculator results (exact, computed by code)
    calls: Annotated[int, operator.add]  # model calls made (not served from the cache)
    steps: Annotated[list, operator.add]
    final: dict


def _reached_model(out):
    return "raw" in out and not out.get("cached")


def _join_context(chunks):
    return "\n\n".join(doc.split("\n\n", 1)[1] for _, doc, _ in chunks)


def _findings_text(records):
    """The verified part answers and their quotes, as the model reads them."""
    findings = []
    for r in records:
        if not r["refused"]:
            quotes = "\n".join(f"  - {q}" for q in r["quotes"])
            findings.append(f"[{r['ticker']} FY{r['fiscal_year']}] {r['answer']}\n  Quotes:\n{quotes}")
    missing = [f"{r['ticker']} FY{r['fiscal_year']}" for r in records if r["refused"]]
    if missing:
        findings.append("No finding could be made for: " + ", ".join(missing))
    return "\n\n".join(findings)


def _read_calcs(text):
    """The calculation requests in the model's reply, or None when the reply is unusable."""
    try:
        calcs = json.loads(text)["calculations"]
        return calcs if isinstance(calcs, list) else None
    except (ValueError, KeyError, TypeError):
        return None


def _read_parts(text, groups):
    """The model's sub-questions as {(ticker, year): question}, or None when the reply is unusable.
    Only company-years that are actually in scope are accepted, each at most once."""
    try:
        data = json.loads(text)
        found = {}
        for p in data["parts"]:
            key = (str(p["ticker"]).upper(), int(p["fiscal_year"]))
            q = str(p["question"]).strip()
            if key in groups and q and len(q) <= 300:
                found.setdefault(key, q)
        return found or None
    except (ValueError, KeyError, TypeError):
        return None


def _merge_retrieval(records, groups):
    """One retrieval-shaped dict for the whole question, so callers (API, evaluator) read it as usual."""
    chunks, matched, sources, distances = {}, [], {}, []
    for r in records:
        for c in r["chunks"]:
            chunks[c[0]] = c
        matched += [m for m in r["matched"] if m not in matched]
        sources.update(r["sources"])
        if r["best_distance"] is not None:
            distances.append(r["best_distance"])
    ordered = sorted(chunks.values(), key=lambda c: (c[2]["ticker"], c[2]["fiscal_year"], c[2]["position"]))
    return {
        "chunks": ordered, "matched": matched, "sources": sources, "groups": groups,
        "description": f"agent: {len(records)} parts", "mode": "agent",
        "best_distance": min(distances) if distances else None,
        "keyword_fallback": any(r["keyword_fallback"] for r in records),
    }


def build_graph(client, collection, use_cache=True, max_attempts=2, **retrieve_kwargs):
    """Compile the graph for one request (the model client and options are captured by the nodes)."""

    def route(state):
        question = state["question"]
        tickers = retrieve_kwargs.get("tickers") or ask.detect_tickers(question)
        years = retrieve_kwargs.get("years") or ask.detect_years(question)
        all_years = retrieve_kwargs.get("all_years") or (not years and any(w in question.lower() for w in ask.TREND_WORDS))
        groups = []
        if tickers:  # a question that names no company is left to the plain pipeline
            try:
                groups = ask.build_where(collection, tickers, years, all_years)[2]
            except LookupError:
                groups = []  # nothing stored matches: the plain pipeline gives the proper refusal
        if not 2 <= len(groups) <= MAX_PARTS:
            groups = []
        return {"groups": groups, "steps": ["route: agent" if groups else "route: plain"]}

    def after_route(state):
        return "decompose" if state["groups"] else "plain"

    def plain(state):
        out = ask.answer_question(client, collection, state["question"], guardrails=True, use_cache=use_cache,
                                  max_attempts=max_attempts, **retrieve_kwargs)
        out["agent"] = {"used": False, "model_calls": int(_reached_model(out))}
        return {"final": out}

    def decompose(state):
        groups = state["groups"]
        filings = "\n".join(f"{t} ({ask.COMPANIES[t][1].title()}) FY{fy}" for t, fy in groups)
        valid = lambda text: _read_parts(text, groups) is not None  # noqa: E731
        text, cached, _ = ask.complete(client, DECOMPOSE_PROMPT.format(filings=filings, question=state["question"]),
                                       use_cache=use_cache, max_attempts=max_attempts, valid=valid)
        planned = _read_parts(text, groups) or {}
        parts = []
        for t, fy in groups:
            # Whatever the model did not give us validly falls back to the original question, narrowed in code.
            q = planned.get((t, fy)) or f"{state['question']} Answer only for {ask.COMPANIES[t][1].title()}, fiscal year {fy}."
            parts.append({"ticker": t, "fiscal_year": fy, "question": q})
        return {"parts": parts, "calls": 0 if cached else 1, "steps": [f"decompose: {len(parts)} parts" + (" (planned)" if planned else " (template)")]}

    def fan_out(state):
        return [Send("answer_part", {"part": p}) for p in state["parts"]]

    def answer_part(payload):
        part = payload["part"]
        scope = {**retrieve_kwargs, "tickers": [part["ticker"]], "years": [part["fiscal_year"]], "all_years": False}
        question = part["question"]
        out = ask.answer_question(client, collection, question, guardrails=True, use_cache=use_cache, max_attempts=max_attempts, **scope)
        calls, retried = int(_reached_model(out)), False
        if out["refused"] and out["reason"] in RETRY_REASONS:
            rewritten, cached, _ = ask.complete(client, REWRITE_PROMPT.format(question=question), json_mode=False,
                                                use_cache=use_cache, max_attempts=max_attempts)
            calls += 0 if cached else 1
            rewritten = rewritten.strip().strip('"')[:300]
            if rewritten and rewritten != question:
                retried = True
                second = ask.answer_question(client, collection, rewritten, guardrails=True, use_cache=use_cache, max_attempts=max_attempts, **scope)
                calls += int(_reached_model(second))
                if not second["refused"]:
                    out = second
        r = out["retrieval"] or {}
        record = {
            "ticker": part["ticker"], "fiscal_year": part["fiscal_year"], "question": question,
            "answer": out["answer"], "refused": out["refused"], "reason": out["reason"], "quotes": out["quotes"],
            "cached": out["cached"], "retried": retried, "failed": out.get("failed", []),
            "chunks": r.get("chunks", []), "matched": r.get("matched", []), "sources": r.get("sources", {}),
            "best_distance": r.get("best_distance"), "keyword_fallback": out.get("search_fallback", False),
            "fallback_used": out.get("fallback_used", False),
        }
        return {"results": [record], "calls": calls,
                "steps": [f"part {part['ticker']} FY{part['fiscal_year']}: " + ("refused" if out["refused"] else "answered") + (" after retry" if retried and not out["refused"] else "")]}

    def calculate(state):
        """Exact arithmetic for questions that ask for a difference, sum or change. The model only names the
        operation and the figures; code checks the figures are in the excerpts and does the sums."""
        records = sorted(state["results"], key=lambda r: (r["ticker"], r["fiscal_year"]))
        answered = [r for r in records if not r["refused"]]
        if not answered or not NEEDS_CALC.search(state["question"]):
            return {"calcs": [], "steps": ["calculate: not needed"]}
        prompt = CALC_PROMPT.format(findings=_findings_text(records), question=state["question"])
        text, cached, _ = ask.complete(client, prompt, use_cache=use_cache, max_attempts=max_attempts,
                                       valid=lambda t: _read_calcs(t) is not None)
        context = _join_context(_merge_retrieval(records, state["groups"])["chunks"])
        results = calculator.compute(_read_calcs(text), context)
        return {"calcs": results, "calls": 0 if cached else 1, "steps": [f"calculate: {len(results)} result(s)"]}

    def synthesize(state):
        records = sorted(state["results"], key=lambda r: (r["ticker"], r["fiscal_year"]))
        groups = state["groups"]
        merged = _merge_retrieval(records, groups)
        calcs = state.get("calcs", [])
        info = {"used": True, "parts": [
            {"ticker": r["ticker"], "fiscal_year": r["fiscal_year"], "question": r["question"], "refused": r["refused"], "retried": r["retried"]}
            for r in records], "steps": state.get("steps", []), "calculations": [c["text"] for c in calcs]}
        base = {"quotes": [], "retrieval": merged, "search_fallback": merged["keyword_fallback"],
                "fallback_used": any(r["fallback_used"] for r in records)}
        all_cached = all(r["cached"] for r in records)
        calls = state.get("calls", 0)

        if all(r["refused"] for r in records):
            info["model_calls"] = calls
            return {"final": {**G.refusal(records[0]["reason"] or "model_declined"), **base, "cached": all_cached, "agent": info}}

        calculated = ""
        if calcs:
            calculated = ("Calculated results (exact, computed by code from figures in the findings; use them for any difference, "
                          "total or percentage and do not do the arithmetic yourself):\n"
                          + "\n".join(f"- {c['text']}" for c in calcs) + "\n\n")
        prompt = SYNTHESIS_PROMPT.format(calculated=calculated, findings=_findings_text(records), question=state["question"])

        parsed, cached, flagged = None, True, False
        for attempt in range(2):  # a second try when the reply is not valid JSON, as in the plain pipeline
            text, was_cached, model = ask.complete(client, prompt, use_cache=use_cache and attempt == 0, max_attempts=max_attempts,
                                                   valid=lambda t: G.parse_output(t) is not None)
            calls += 0 if was_cached else 1
            cached = cached and was_cached
            flagged = flagged or model != ask.MODEL
            parsed = G.parse_output(text)
            if parsed is not None:
                break
        base["fallback_used"] = base["fallback_used"] or flagged
        info["model_calls"] = calls

        # The same checks as every other answer, against the excerpts of all the parts together. The
        # calculator's results count as grounded figures; quotations still must come from the excerpts.
        context = _join_context(merged["chunks"])
        provided = {(m["ticker"], m["fiscal_year"]) for _, _, m in merged["chunks"]}
        verdict = G.verify(parsed, context, provided, calculated="\n".join(c["text"] for c in calcs))
        base["cached"] = all_cached and cached
        if verdict:
            return {"final": {**verdict, **base, "agent": info}}
        return {"final": {"answer": parsed["answer"], "refused": False, "reason": None, **{**base, "quotes": parsed["quotes"]}, "agent": info}}

    graph = StateGraph(State)
    graph.add_node("route", route)
    graph.add_node("plain", plain)
    graph.add_node("decompose", decompose)
    graph.add_node("answer_part", answer_part)
    graph.add_node("calculate", calculate)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, {"plain": "plain", "decompose": "decompose"})
    graph.add_conditional_edges("decompose", fan_out, ["answer_part"])
    graph.add_edge("answer_part", "calculate")
    graph.add_edge("calculate", "synthesize")
    graph.add_edge("plain", END)
    graph.add_edge("synthesize", END)
    return graph.compile()


def answer(client, collection, question, guardrails=True, use_cache=True, max_attempts=2, **retrieve_kwargs):
    """Answer like ask.answer_question, but split multi-company or multi-year questions into parts.
    The result has the same keys, plus "agent" (whether it split the question, the parts, model calls)."""
    assert guardrails, "the agent always runs with guardrails"
    graph = build_graph(client, collection, use_cache=use_cache, max_attempts=max_attempts, **retrieve_kwargs)
    state = graph.invoke({"question": question}, config={"max_concurrency": MAX_CONCURRENCY})
    return state["final"]


def diagram():
    """The graph as a Mermaid diagram (for the notes)."""
    return build_graph(None, None).get_graph().draw_mermaid()
