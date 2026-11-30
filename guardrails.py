"""Guardrails: refuse to answer when the filings do not support an answer.

A model asked about something the excerpts do not contain tends to answer with the nearest thing it
can find (a different year, a different company, a figure that merely looks relevant). These checks
run in code, on the model's output, so a confident but unsupported answer becomes "I don't know".

    parse_output     read the model's JSON answer
    verify           check quotes, figures and citations against the excerpts that were provided
    refusal          the one standard shape of an "I don't know" result
"""
import json
import re

NOT_KNOWN = "I don't know. The filings I have don't contain a reliable answer to that question."

# Why a question was refused, in words a user can read. The code is kept in logs and the API.
REASONS = {
    "no_filing": "No filing matches the company or year asked about.",
    "low_relevance": "Nothing in the filings is close to what was asked.",
    "model_declined": "The excerpts found do not state the answer.",
    "bad_format": "The answer could not be read back reliably.",
    "no_evidence": "The answer came with no supporting quotation.",
    "unverified_quote": "A supporting quotation was not found in the filings.",
    "ungrounded_number": "A figure in the answer does not appear in the filings.",
    "bad_citation": "The answer cited a source that was not provided.",
}


def refusal(reason, detail="", failed=None):
    """The standard refusal. `detail` adds specifics (for example the years that are available);
    `failed` lists the exact quotations, figures or citations that did not check out, for the logs."""
    text = NOT_KNOWN + (" " + detail if detail else " " + REASONS[reason])
    return {"answer": text, "refused": True, "reason": reason, "failed": failed or []}


# ---------------------------------------------------------------- reading the model's answer
def parse_output(raw):
    """Return {'answerable', 'answer', 'quotes'} from the model's JSON, or None if unreadable."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answerable"), bool):
        return None
    answer = data.get("answer", "")
    quotes = data.get("quotes", [])
    if not isinstance(answer, str) or not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
        return None
    return {"answerable": data["answerable"], "answer": answer.strip(), "quotes": quotes}


# ---------------------------------------------------------------- quotes
def squash(text):
    """Letters and digits only, lower case: so a quotation still matches if the model changed
    spacing, punctuation, or the '|' separators used to render table rows."""
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def _tokens(text):
    """Lower-case words and numbers; thousands separators removed so 94,827 becomes 94827."""
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=\d),(?=\d)", "", text.casefold()))


def _words_in_order(fragment, positions, slack=15):
    """True if the fragment's words and numbers appear in order, close together, in the source.
    This accepts a table row quoted without some of its columns, and nothing invented: the span
    allowed is only twice the fragment's length plus a little slack."""
    words = _tokens(fragment)
    if not words or any(w not in positions for w in words):
        return False
    limit = 2 * len(words) + slack
    for start in positions[words[0]]:
        at, ok = start, True
        for w in words[1:]:
            later = [p for p in positions[w] if p > at]
            if not later or later[0] - start > limit:
                ok = False
                break
            at = later[0]
        if ok:
            return True
    return False


_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")


def quotes_supported(quotes, context):
    """Every quotation must come from the excerpts. A quotation may skip text with '...': each piece
    is checked on its own, and counts if it appears word for word or, for a table row quoted with
    some columns left out, with its words and numbers in order close together. Returns the
    quotations that do not check out."""
    haystack = squash(context)
    positions = {}
    for i, w in enumerate(_tokens(context)):
        positions.setdefault(w, []).append(i)

    unsupported = []
    for quote in quotes:
        pieces = [p for p in _ELLIPSIS.split(quote) if len(_tokens(p)) >= 3]
        verified = bool(pieces) and all(
            squash(p) in haystack or _words_in_order(p, positions) for p in pieces
        )
        if not verified:
            unsupported.append(quote)
    return unsupported


# ---------------------------------------------------------------- figures
_NUMBER = re.compile(r"(?<![\w.])\$?(\d[\d,]*)(\.\d+)?(?!-[A-Za-z])(\s*%)?")
_SCALES = (1.0, 1e3, 1e6, 1e-3, 1e-6)  # "$416.2 billion" against 416,161 (millions), and so on


def numbers_in(text, skip_years=True):
    """(value, decimals_shown, is_percent) for each figure in the text. Years and citations are skipped."""
    text = re.sub(r"\[[^\]]*\]", " ", text)  # citations such as [AAPL FY2025 Item 7]
    found = []
    for m in _NUMBER.finditer(text):
        whole, frac, pct = m.group(1), m.group(2), m.group(3)
        value = float(whole.replace(",", "") + (frac or ""))
        if skip_years and not frac and "," not in whole and len(whole) == 4 and 1900 <= value <= 2100:
            continue
        found.append((value, len(frac) - 1 if frac else 0, bool(pct)))
    return found


def _matches(shown, decimals, target):
    """Does the figure as written equal `target`, allowing for rounding and a change of units?"""
    for scale in _SCALES:
        allowed = max(0.5 * 10 ** (-decimals) * scale, 1e-3 * abs(target))
        if abs(shown * scale - target) <= allowed:
            return True
    return False


def ungrounded_numbers(answer, context):
    """Figures in the answer that appear neither in the excerpts nor as a visible calculation
    (difference, sum, ratio or percentage) from two other figures in the answer that do."""
    context_values = [v for v, _, _ in numbers_in(context, skip_years=False)]
    shown = numbers_in(answer)
    shown = [(v, d, p) for v, d, p in shown if v >= 10 or p]  # list numbers and tiny counts are not claims
    direct = [(v, d, p) for v, d, p in shown if any(_matches(v, d, c) for c in context_values)]
    verified = [v for v, _, _ in direct]  # figures that are proven so far: in the excerpts, or a visible calculation
    unexplained = []
    for value, decimals, is_pct in shown:
        if (value, decimals, is_pct) in direct:
            continue
        base = [x[0] for x in direct if x[0] != value]
        derived = set()
        for i, a in enumerate(base):
            for b in base[i + 1:]:
                derived |= {abs(a - b), a + b}
                for x, y in ((a, b), (b, a)):
                    if y:
                        derived |= {x / y * 100, abs(x - y) / y * 100, x / y}
        slack = 0.6 if is_pct else 0.0  # percentages are quoted rounded; allow a little
        if any(abs(value - t) <= max(0.5 * 10 ** (-decimals), 1e-3 * abs(t), slack) for t in derived):
            verified.append(value)
        else:
            unexplained.append((value, decimals, is_pct))
    # A calculated figure stated only in other units ("$385.1 billion" for 385,085 million) stays refused: the
    # model's own rounding is not checked. But a restatement of a figure already verified above, in the same
    # answer ("$106,132 million ... about $106.13 billion"), is accepted. Percentages are never rescaled.
    bad = [v for v, d, p in unexplained if p or not any(_matches(v, d, t) for t in verified if t != v)]
    return bad


# ---------------------------------------------------------------- citations
_CITATION = re.compile(r"\[([A-Z]{2,5}) FY(\d{4})")


def citations_unsupported(answer, provided):
    """Citations whose company and fiscal year were not among the excerpts. `provided` is a set of
    (ticker, fiscal_year) pairs."""
    return [f"{t} FY{y}" for t, y in _CITATION.findall(answer) if (t, int(y)) not in provided]


# ---------------------------------------------------------------- the whole check
def verify(parsed, context, provided, calculated=""):
    """Run every check on a parsed answer. Returns a refusal dict, or None when the answer is supported.
    `calculated` is text of results computed by code from figures in the excerpts (see calculator.py); the
    answer's figures may match it, but quotations are still checked against the excerpts alone."""
    if parsed is None:
        return refusal("bad_format")
    if not parsed["answerable"]:
        return refusal("model_declined")
    if not parsed["quotes"]:
        return refusal("no_evidence")
    # Keep only the quotations that check out, and show only those. One imperfect extra quotation
    # (a model tidying a table, say) must not sink an answer that has real supporting text; but an
    # answer with no verified quotation at all is refused.
    bad_quotes = quotes_supported(parsed["quotes"], context)
    verified = [q for q in parsed["quotes"] if q not in bad_quotes]
    if not verified:
        return refusal("unverified_quote", failed=bad_quotes)
    parsed["quotes"] = verified
    parsed["dropped_quotes"] = bad_quotes
    numbers_context = f"{context}\n{calculated}" if calculated else context
    bad_numbers = ungrounded_numbers(parsed["answer"], numbers_context)
    if bad_numbers:
        return refusal("ungrounded_number", failed=[f"{n:g}" for n in bad_numbers])
    bad_citations = citations_unsupported(parsed["answer"], provided)
    if bad_citations:
        return refusal("bad_citation", failed=bad_citations)
    return None
