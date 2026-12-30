# calvary-finance
aplikasi keuangan untuk personal dan bisnis

# Calvary Finance · v0.1
Local single-user finance prototype for Indonesian chat. Personal and business workspaces are separate.

## Quick start
Python 3.11+:
```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. No API key or LLM required.

## Architecture
- Tiny train-on-start character n-gram TF-IDF + logistic regression classifier using synthetic intent examples.
- Deterministic rules extract currency, wallet, category and workspace; intent rules can override classifier predictions.
- Every entry must be reviewed before saving. Unsupported and multi-amount messages require manual review; the parser does not write entries.
- FastAPI and SQLite; integer Rupiah amounts; independent personal/business cash-flow totals; soft cancellation.
- Web chat only. No messaging integration, outside service access, financial account connections, or payment functionality.
- This is not IndoBERT: a fine-tuned Indonesian encoder can be evaluated against the baseline after a labeled, independently split dataset is available.

## Limitations
Use fictional test data only. This app lacks authentication, account-level isolation, encryption, double-entry journals, debt/transfer accounting, date-filtered reports and opening balances. Do NOT expose it publicly or use it as an accounting system of record. All displayed totals are net recorded cash flows, not verified bank balances, income statements or cash on hand. The classifier score is not calibrated confidence. Synthetic examples are not a representative benchmark.
 
## Tests
```sh
pip install httpx
python -m unittest discover -s tests -v
```
Tests cover smoke cases, validation, workspace separation, persistence and cancellation.
