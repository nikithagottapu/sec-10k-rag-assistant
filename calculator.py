"""Exact arithmetic for the agent: differences, sums and percentage changes.

The model never does the arithmetic. It names an operation and the figures to use; this code checks that
every figure really appears in the filing excerpts, computes the result with decimals, and returns it as
text the merged answer may quote (and that the figure check accepts). A figure that is not in the excerpts,
an unknown operation or a wrong number of figures is dropped, not guessed.
"""
import re
import textwrap
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

import guardrails as G

OPS = {"difference": (2, 2), "sum": (2, 6), "percent_change": (2, 2)}  # operation -> (fewest, most) figures
LABEL_LIMIT = 160  # characters kept from the model's description of a calculation


_FIGURE = re.compile(r"^\s*\(?\s*(-?)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:million|billion|thousand|m|bn|k)?\s*\)?\s*$", re.I)


def _decimal(value):
    """The figure as a Decimal, or None. Accepts 1234, "1,234", "$1,234.5" and "$1,234 million"; the unit
    word is ignored because the figure itself must still match the excerpts exactly (see _in_context)."""
    m = _FIGURE.match(str(value))
    if not m:
        return None
    try:
        return Decimal(m.group(1) + m.group(2).replace(",", ""))
    except InvalidOperation:
        return None


def _in_context(value, context_values):
    """Is the figure exactly one of the numbers in the excerpts? No rounding and no change of units: a
    figure the model invents must not pass because it happens to sit close to a real one."""
    target = float(abs(value))
    return any(abs(target - c) < 1e-9 for c in context_values)


def _fmt(value, places=0):
    value = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{value:,.{places}f}"


def compute(requests, context):
    """requests: [{"op": ..., "values": [...], "label": "..."}] as proposed by the model.
    Returns [{"op", "label", "values", "result", "text"}] for the requests that are valid and grounded."""
    context_values = [v for v, _, _ in G.numbers_in(context, skip_years=False)]
    done = []
    for req in requests or []:
        try:
            op = str(req["op"])
            raw = req["values"]
            low, high = OPS[op]
            if not isinstance(raw, list) or not low <= len(raw) <= high:
                continue
            values = [_decimal(v) for v in raw]
            if any(v is None or not _in_context(v, context_values) for v in values):
                continue  # a figure the filing does not contain: never calculate with it
            # shortened only at a word boundary: the merged answer may repeat the label to the reader
            label = textwrap.shorten(str(req.get("label", op)), LABEL_LIMIT, placeholder="") or op
        except (KeyError, TypeError, ValueError):
            continue

        if op == "difference":
            a, b = values
            result = a - b
            text = f"{label}: {_fmt(a)} - {_fmt(b)} = {_fmt(result)}"
        elif op == "sum":
            result = sum(values)
            text = f"{label}: " + " + ".join(_fmt(v) for v in values) + f" = {_fmt(result)}"
        else:  # percent_change from the first figure to the second
            old, new = values
            if old == 0:
                continue
            result = (new - old) / old * 100
            text = f"{label}: ({_fmt(new)} - {_fmt(old)}) / {_fmt(old)} = {_fmt(result, 2)}%"
        done.append({"op": op, "label": label, "values": [str(v) for v in values], "result": str(result), "text": text})
    return done
