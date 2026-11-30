# SEC 10-K Document Intelligence Assistant

[![CI](https://github.com/nikithagottapu/sec-10k-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/nikithagottapu/sec-10k-rag-assistant/actions/workflows/ci.yml)

Ask questions about the annual reports of Apple, Microsoft, Amazon, Tesla and Accenture. Answers cite the filing and are checked against its text; when the check fails, the reply is "I don't know".

**Data:** 17 SEC filings (3 fiscal years per company, including 10-K/A amendments), 1,800 indexed passages.
**Stack:** Python, FastAPI, Gemini, ChromaDB, BM25, LangGraph, Docker, GitHub Actions.

## Features

**Search**
- Vector search by default, with keyword (BM25) and hybrid modes
- Detects companies and years in the question, tolerating misspelled company names
- Searches each company's latest filing unless a year or trend is asked for
- Adds neighbouring passages for context

**Answers and guardrails**
- Cited, structured answers with supporting quotes
- Checks every quote, figure and citation against the retrieved text
- Refuses with a reason: no such filing, off-topic, not stated in the filings, or failed verification
- Refuses hypothetical "what if" questions
- Calculates margins, differences and shares only from reported figures

**Agent (automatic in the chat page; `"agent": true` in the API)**

For comparisons across companies or years:
1. Decides whether the question needs splitting (up to 6 company-years)
2. Writes one sub-question per company and year, and answers them in parallel
3. Retries a failed part once with a rewritten query
4. Computes differences, sums and percentage changes in code, using only figures found in the excerpts
5. Merges the parts, says what could not be answered, and verifies the final answer again

A split question uses several model calls, so the API leaves the agent off unless asked. Single-company, single-year questions take the normal path.

**API and web page**
- Chat page with feedback buttons; add `?details` to the address to see the evidence behind answers
- `POST /ask`, `GET /chunks/{id}`, `POST /feedback`, `GET /filings`, `GET /health`, docs at `/docs`
- Input validation, optional API key, per-client rate limits, request IDs

**Reliability**
- Backup model when the main one is down or over quota
- Keyword search when embedding fails
- Cached answers and question embeddings

**Ingestion**
- Downloads filings from SEC EDGAR, parses, chunks and embeds them
- Resumable within API quotas; re-indexes only what changed

## Run it

Needs Python 3.11 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add your GOOGLE_API_KEY
python index_snapshot.py build    # builds the search index, no API calls
uvicorn api:app
```

Open http://127.0.0.1:8000. From the command line:

```bash
python ask.py "What were Apple's total net sales in fiscal 2025?"
```

With Docker, after building the index: `docker build -t sec-qa .` then `docker run -p 8000:8000 --env-file .env sec-qa`

## Results

### Accuracy

| Test | Recall | Right filing | Answer | Abstain | Wrongly refused |
|---|---|---|---|---|---|
| Plain pipeline, 31 held-out questions | 98% | 100% | 96% | 100% | – |
| Plain pipeline, 29 comparison and metric questions | 92% | – | 80% (20/25) | – | 8% (2/25) |
| Agent, same 29 questions | 100% | 97% | 92% (23/25) | 100% | 4% (1/25) |
| "What if" questions | – | – | – | 16/16 refused | – |

Search methods on the held-out set (vector / hybrid / keyword): answer 96% / 89% / 78%, recall 98% / 91% / 59%.

### Speed, cost and capacity

| Measure | Result |
|---|---|
| Response time, plain pipeline, uncached | typical (p50) 3.1 s, p95 4.7 s |
| Local retrieval time | 26 ms, down from 197 ms |
| Cost per 1,000 plain questions | about $4.43, calculated from token use and list prices |
| Agent compared with plain | about 5 model calls and 3–4 times the response time |
| API load test | about 27 requests per second, with the model call simulated |

*Small test sets, mostly run once; the 29-question set was tuned against, and a backup model wrote 11 of its agent answers. Held-out, speed, cost and load figures predate the latest changes.*

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
python tests/test_api.py          # also: test_agent, test_fallback, test_guardrail_figures, test_refusal_scorer
python evaluate.py --help         # accuracy evaluation (uses API quota)
```

CI runs linting, 123 offline checks and a Docker build on every push. Deployment notes are in [DEPLOY.md](DEPLOY.md); the project is not currently hosted.
