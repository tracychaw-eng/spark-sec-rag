"""
Download the most recent 10-K filing for each ticker in tickers.txt from SEC EDGAR.

Runs on your HOST (not in the Spark container).
    python jobs/00_fetch_filings.py

If you already have your own edgar_downloader.py, use that instead and drop the
HTML files into ./data/raw/ with filename pattern: TICKER_YYYY-MM-DD.html
"""
import time
from pathlib import Path
import requests

# SEC requires a real User-Agent. Change to your email before running.
HEADERS = {"User-Agent": "Tracy Zou tracychaw@gmail.com"}
DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def get_cik(ticker: str, ticker_map: dict) -> str:
    for entry in ticker_map.values():
        if entry["ticker"].upper() == ticker.upper():
            return str(entry["cik_str"]).zfill(10)
    raise ValueError(f"CIK not found for {ticker}")


def get_latest_10k(cik: str):
    """Return (URL, filing_date) of the most recent 10-K."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    filings = r.json()["filings"]["recent"]
    for i, form in enumerate(filings["form"]):
        if form == "10-K":
            accession = filings["accessionNumber"][i].replace("-", "")
            primary_doc = filings["primaryDocument"][i]
            filing_date = filings["filingDate"][i]
            return (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{primary_doc}",
                filing_date,
            )
    raise ValueError(f"No 10-K found for CIK {cik}")


def fetch_one(ticker: str, ticker_map: dict):
    cik = get_cik(ticker, ticker_map)
    url, filing_date = get_latest_10k(cik)
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    out = DATA_DIR / f"{ticker}_{filing_date}.html"
    out.write_text(r.text, encoding="utf-8")
    print(f"  saved {out.name} ({len(r.text):,} bytes)")
    time.sleep(0.15)  # SEC rate limit: 10 req/sec, be polite


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching SEC ticker map...")
    tm = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=HEADERS,
        timeout=30,
    )
    tm.raise_for_status()
    ticker_map = tm.json()

    tickers_file = Path(__file__).parent.parent / "tickers.txt"
    tickers = [t.strip() for t in tickers_file.read_text().splitlines() if t.strip()]
    print(f"Fetching {len(tickers)} 10-K filings to {DATA_DIR}/")

    ok, fail = 0, 0
    for t in tickers:
        try:
            print(f"{t}:")
            fetch_one(t, ticker_map)
            ok += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            fail += 1
    print(f"\nDone: {ok} succeeded, {fail} failed")


if __name__ == "__main__":
    main()
