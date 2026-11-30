import os

import requests
from dotenv import load_dotenv

load_dotenv()

URL = "https://www.sec.gov/files/company_tickers.json"
TICKERS = ["AAPL", "MSFT", "AMZN", "TSLA", "ACN"]

# SEC requires a User-Agent that identifies the requester (name + contact email).
user_agent = os.getenv("SEC_USER_AGENT", "Document Intelligence Agent contact@example.com")

response = requests.get(URL, headers={"User-Agent": user_agent}, timeout=30)
response.raise_for_status()

by_ticker = {entry["ticker"]: entry for entry in response.json().values()}

for ticker in TICKERS:
    entry = by_ticker.get(ticker)
    if entry is None:
        print(f"{ticker}: not found")
        continue
    cik = str(entry["cik_str"]).zfill(10)
    print(f"{ticker}: CIK {cik} ({entry['title']})")
