"""
Parse 10-K HTML, extract main body text, chunk to ~500-token windows.

Run:
    docker exec spark-master spark-submit /opt/spark/jobs/02_parse_chunk.py

Reads:  /opt/spark/data/processed/01_filings/
Writes: /opt/spark/data/processed/02_chunks/   (Parquet, partitioned by filing_year/ticker)

Key engineering note: uses pandas_udf (vectorized) for HTML parsing + chunking.
That's ~5–10x faster than a row-by-row Python UDF because the JVM↔Python boundary
is crossed once per batch instead of once per row.
"""
import time
import pandas as pd
from bs4 import BeautifulSoup
import tiktoken

from pyspark.sql import SparkSession
from pyspark.sql.functions import pandas_udf, col, explode
from pyspark.sql.types import ArrayType, StructType, StructField, StringType, IntegerType

IN = "/opt/spark/data/processed/01_filings"
OUT = "/opt/spark/data/processed/02_chunks"
TARGET_TOKENS = 500
OVERLAP_TOKENS = 50


def extract_text(html: str) -> str:
    """HTML → clean text. Drops scripts/styles/tables (tables are mostly numeric noise)."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ", strip=True).split())


chunk_schema = ArrayType(StructType([
    StructField("chunk_id", IntegerType()),
    StructField("text", StringType()),
    StructField("token_count", IntegerType()),
]))


@pandas_udf(chunk_schema)
def chunk_text_udf(htmls: pd.Series) -> pd.Series:
    """Vectorized: HTML batch → list of chunk dicts per filing."""
    enc = tiktoken.get_encoding("cl100k_base")
    out = []
    step = TARGET_TOKENS - OVERLAP_TOKENS
    for html in htmls:
        text = extract_text(html)
        tokens = enc.encode(text)
        chunks = []
        idx = 0
        for start in range(0, len(tokens), step):
            window = tokens[start:start + TARGET_TOKENS]
            if len(window) < 50:  # drop tiny tail
                break
            chunks.append({
                "chunk_id": idx,
                "text": enc.decode(window),
                "token_count": len(window),
            })
            idx += 1
        out.append(chunks)
    return pd.Series(out)


def main():
    spark = (
        SparkSession.builder
        .appName("02_parse_chunk")
        .master("spark://spark-master:7077")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    t0 = time.time()
    df = spark.read.parquet(IN)
    n_filings = df.count()

    chunked = (df
        .withColumn("chunks", chunk_text_udf(col("html")))
        .select("ticker", "filing_date", "filing_year", explode("chunks").alias("chunk"))
        .select(
            "ticker", "filing_date", "filing_year",
            col("chunk.chunk_id").alias("chunk_id"),
            col("chunk.text").alias("text"),
            col("chunk.token_count").alias("token_count"),
        )
    )

    chunked.cache()
    n_chunks = chunked.count()
    elapsed = time.time() - t0
    print(f"\n=== 02_parse_chunk RESULTS ===")
    print(f"Filings:     {n_filings}")
    print(f"Chunks:      {n_chunks}")
    print(f"Elapsed:     {elapsed:.2f}s")
    print(f"Throughput:  {n_chunks / elapsed:.1f} chunks/sec")
    print(f"==============================\n")

    chunked.groupBy("ticker").count().orderBy(col("count").desc()).show(10)
    chunked.select("token_count").describe().show()

    (chunked.write
        .mode("overwrite")
        .partitionBy("filing_year", "ticker")
        .parquet(OUT))

    print(f"Wrote {n_chunks} chunks to {OUT}")
    spark.stop()


if __name__ == "__main__":
    main()
