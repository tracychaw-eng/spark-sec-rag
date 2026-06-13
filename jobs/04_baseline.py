"""
Single-threaded reference implementation for benchmarking against PySpark.

Run on your HOST (NOT in container) so both implementations compete on the same box:
    python jobs/04_baseline.py

Compares apples-to-apples against the PySpark timings printed by 02_parse_chunk.py.
"""
import time
import json
from pathlib import Path
from bs4 import BeautifulSoup
import tiktoken

RAW = Path(__file__).parent.parent / "data" / "raw"
OUT = Path(__file__).parent.parent / "data" / "processed" / "04_baseline.json"
TARGET = 500
OVERLAP = 50


def main():
    enc = tiktoken.get_encoding("cl100k_base")
    files = sorted(RAW.glob("*.html"))
    print(f"Baseline: processing {len(files)} files single-threaded...")

    t0 = time.time()
    n_chunks = 0
    for fp in files:
        html = fp.read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "table"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ", strip=True).split())
        tokens = enc.encode(text)
        step = TARGET - OVERLAP
        for start in range(0, len(tokens), step):
            if len(tokens[start:start + TARGET]) < 50:
                break
            n_chunks += 1
    elapsed = time.time() - t0

    result = {
        "mode": "baseline_single_threaded",
        "n_filings": len(files),
        "n_chunks": n_chunks,
        "elapsed_sec": round(elapsed, 2),
        "chunks_per_sec": round(n_chunks / elapsed, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
