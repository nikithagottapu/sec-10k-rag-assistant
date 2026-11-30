"""Tests for guardrails.ungrounded_numbers (the figure check). Run:  python tests/test_guardrail_figures.py
No model or network calls.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guardrails as G  # noqa: E402

CONTEXT = (
    "Payments for dividends and dividend equivalents | ( 15,421 ) | ( 15,234 ) | ( 15,025 )\n"
    "Repurchases of common stock | ( 90,711 ) | ( 94,949 ) | ( 77,550 )\n"
    "Total net sales | 416,161 | 391,035 | 383,285\n"
)
results = []


def check(name, bad, expect_bad):
    ok = (len(bad) > 0) == expect_bad
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + f"  [flagged: {bad}]")


# the C24 case: a correct sum restated in billions used to be flagged as ungrounded
check("sum shown in millions and restated in billions",
      G.ungrounded_numbers("Apple paid $15,421 million in dividends and $90,711 million in buybacks, "
                           "a total of $106,132 million (about $106.13 billion).", CONTEXT), False)
check("sum in millions only (already worked)",
      G.ungrounded_numbers("Dividends of $15,421 million plus buybacks of $90,711 million is $106,132 million.", CONTEXT), False)
check("a WRONG sum is still flagged (the plain model's 126,132)",
      G.ungrounded_numbers("Dividends of $15,421 million plus buybacks of $90,711 million is $126,132 million.", CONTEXT), True)
check("a wrong sum restated in billions is still flagged",
      G.ungrounded_numbers("Dividends of $15,421 million and buybacks of $90,711 million total $126.13 billion.", CONTEXT), True)
check("an unrelated figure in billions is flagged",
      G.ungrounded_numbers("Dividends of $15,421 million and buybacks of $90,711 million; sales grew to $52.4 billion.", CONTEXT), True)
check("a difference restated in billions is accepted",
      G.ungrounded_numbers("Buybacks of $90,711 million exceeded dividends of $15,421 million by $75,290 million "
                           "($75.29 billion).", CONTEXT), False)
check("a percentage is not rescaled into a large figure",
      G.ungrounded_numbers("Dividends of $15,421 million and buybacks of $90,711 million; the share was 99.0%.", CONTEXT), True)
check("a difference stated ONLY in other units stays refused (the model's own rounding is not trusted)",
      G.ungrounded_numbers("Buybacks of $90,711 million exceeded dividends of $15,421 million by $75.29 billion.", CONTEXT), True)
check("a figure copied from the filing in billions is accepted (existing behaviour)",
      G.ungrounded_numbers("Apple's total net sales were $416.2 billion.", CONTEXT), False)

print(f"\n{sum(results)}/{len(results)} figure-check cases pass")
sys.exit(0 if all(results) else 1)
