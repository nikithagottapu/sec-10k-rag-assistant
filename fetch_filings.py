import json
import os
import re
import time
import warnings
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

TICKERS = ["AAPL", "MSFT", "AMZN", "TSLA", "ACN"]
FORM = "10-K"
AMENDMENT_FORM = "10-K/A"
YEARS = 3  # how many of the most recent annual reports to download per company
OUT_DIR = Path("data/filings")
MANIFEST = OUT_DIR / "manifest.json"

# SEC requires a User-Agent that identifies the requester (name + contact email).
HEADERS = {
    "User-Agent": os.getenv("SEC_USER_AGENT", "Document Intelligence Agent contact@example.com")
}


def get(url):
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    time.sleep(0.2)  # stay well under SEC's 10 requests/second limit
    return response


def recent_filings(cik, form, count):
    """Return the newest `count` filings of `form` as dicts, newest first."""
    recent = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    filings = []
    for i, f in enumerate(recent["form"]):
        if f == form:
            filings.append({
                "accession": recent["accessionNumber"][i],
                "document": recent["primaryDocument"][i],
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
            })
        if len(filings) == count:
            break
    return filings


def looks_like_full_report(html):
    """True if an amendment carries the financial statements, i.e. it may restate figures.
    Part III-only amendments (directors, pay, ownership) never contain Item 8."""
    text = BeautifulSoup(html, "lxml").get_text(" ")
    return bool(re.search(r"item\s+8\.?\s*[|:\-]?\s*financial statements", text, re.IGNORECASE))


OUT_DIR.mkdir(parents=True, exist_ok=True)
manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

companies = {
    e["ticker"]: e
    for e in get("https://www.sec.gov/files/company_tickers.json").json().values()
}

for ticker in TICKERS:
    cik = companies[ticker]["cik_str"]
    annual = recent_filings(cik, FORM, YEARS)
    # Only amendments to an annual report we hold. They are kept as supplements next to the
    # original (never replacing it): the usual one only adds Part III (directors, pay, ownership).
    periods = {f["report_date"] for f in annual}
    amendments = [f for f in recent_filings(cik, AMENDMENT_FORM, 20) if f["report_date"] in periods]

    for form, filing in [(FORM, f) for f in annual] + [(AMENDMENT_FORM, f) for f in amendments]:
        slug = form.replace("/", "-")
        name = f"{ticker}_{slug}_{filing['filing_date']}{Path(filing['document']).suffix}"
        path = OUT_DIR / name
        # The fiscal year is the year the reporting period ends (Apple's FY2025 ends Sep 2025).
        manifest[name] = {
            "form": form,
            "fiscal_year": int(filing["report_date"][:4]),
            "report_date": filing["report_date"],
            "filing_date": filing["filing_date"],
        }
        label = f"{ticker}: FY{manifest[name]['fiscal_year']} {form}"
        if path.exists():
            print(f"{label} already downloaded ({name})")
            continue
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik}/"
            f"{filing['accession'].replace('-', '')}/{filing['document']}"
        )
        content = get(url).content
        path.write_bytes(content)
        print(f"{label} filed {filing['filing_date']} -> {name} ({path.stat().st_size / 1024:.0f} KB)")
        if form == AMENDMENT_FORM and looks_like_full_report(content):
            print(f"  WARNING: {name} contains financial statements. It may restate figures, but it is "
                  f"stored as a supplement and does NOT replace the original. Review it.")

MANIFEST.write_text(json.dumps(manifest, indent=2))
