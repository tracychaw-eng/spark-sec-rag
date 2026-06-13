# spark-sec-rag

PySpark preprocessing layer for the `llamaindex-sec` RAG pipeline. Scales 10-K
ingestion, parsing, chunking, and embedding generation across a 2-worker Spark
cluster with partitioned Parquet output.

## Architecture

```
SEC EDGAR (HTML)
       │
       ▼
 ┌─────────────┐   ┌──────────────────┐   ┌─────────────────┐   ┌─────────────────────┐
 │ 01_ingest   │ → │ 02_parse_chunk   │ → │ 03_embed        │ → │ Pinecone upsert     │
 │ wholeText   │   │ pandas_udf       │   │ mapPartitions   │   │ (downstream)        │
 │ → Parquet   │   │ BeautifulSoup +  │   │ OpenAI batch    │   │                     │
 │ part by yr  │   │ tiktoken         │   │ part by yr/tkr  │   │                     │
 └─────────────┘   └──────────────────┘   └─────────────────┘   └─────────────────────┘
```

## Quick start (Windows PowerShell)

```powershell
# 1. Configure your API key
copy .env.example .env
# Edit .env, replace with your real OPENAI_API_KEY

# 2. Build and start the Spark cluster
docker compose up -d --build

# 3. Verify the cluster is up (open in browser)
start http://localhost:8080

# 4. Fetch filings (runs on your host; needs requests installed)
pip install -r requirements.txt
python jobs/00_fetch_filings.py

# 5. Run the Spark jobs
docker exec spark-master spark-submit /opt/spark/jobs/01_ingest.py
docker exec spark-master spark-submit /opt/spark/jobs/02_parse_chunk.py
docker exec spark-master spark-submit /opt/spark/jobs/03_embed.py

# 6. Run the baseline benchmark (single-threaded, on host)
python jobs/04_baseline.py

# 7. Verify partition pruning
docker exec spark-master spark-submit /opt/spark/jobs/05_query.py

# 8. Tear down
docker compose down
```

## Spark UIs

- Master UI:        http://localhost:8080  (workers, applications, completed jobs)
- Application UI:   http://localhost:4040  (only while a job is running — DAG, stages)

## What's in the data directory after a full run

```
data/
├── raw/                          # HTML 10-Ks from EDGAR
│   ├── AAPL_2024-11-01.html
│   └── ...
└── processed/
    ├── 01_filings/               # partitioned by filing_year
    │   └── filing_year=2024/
    ├── 02_chunks/                # partitioned by filing_year/ticker
    │   └── filing_year=2024/
    │       └── ticker=AAPL/
    ├── 03_embeddings/            # partitioned, ready for Pinecone upsert
    │   └── filing_year=2024/
    │       └── ticker=AAPL/
    └── 04_baseline.json          # baseline benchmark result
```

## See SCALING.md for the full writeup and benchmark methodology.
