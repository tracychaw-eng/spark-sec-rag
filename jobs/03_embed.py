"""
Generate embeddings via OpenAI using mapPartitions for client reuse + batching.

Run:
    docker exec spark-master spark-submit /opt/spark/jobs/03_embed.py

Reads:  /opt/spark/data/processed/02_chunks/
Writes: /opt/spark/data/processed/03_embeddings/  (Parquet, partitioned)

CORE INTERVIEW TALKING POINT:
  Why mapPartitions, not map?
    map → creates one OpenAI client per row (thousands of clients) and makes one
          API call per chunk (instant rate-limit ban, ~10x cost in handshakes).
    mapPartitions → one client per partition, batches 100 chunks per API call.
          This is the standard pattern for any "Spark + external API" workload.
"""

import os
import time
from typing import Iterator
from openai import OpenAI

from pyspark.sql import SparkSession, Row
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, ArrayType, FloatType,
)

IN = "/opt/spark/data/processed/02_chunks"
OUT = "/opt/spark/data/processed/03_embeddings"
MODEL = "text-embedding-3-small"
BATCH_SIZE = 100
MAX_ATTEMPTS = 5


def embed_partition(rows: Iterator[Row]) -> Iterator[Row]:
    """One OpenAI client per partition, batched API calls with inline retry.

    Inline retry (not tenacity @retry) because decorators that hold thread-local
    state cannot be serialized by cloudpickle for shipping to executors.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in worker environment (.env)")
    client = OpenAI(api_key=api_key)

    def embed_batch(texts):
        for attempt in range(MAX_ATTEMPTS):
            try:
                resp = client.embeddings.create(model=MODEL, input=texts)
                return [d.embedding for d in resp.data]
            except Exception:
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(min(30, 2 ** attempt))  # exponential backoff

    def flush(buffer):
        embeddings = embed_batch([r["text"] for r in buffer])
        for row, emb in zip(buffer, embeddings):
            yield Row(
                ticker=row["ticker"],
                filing_date=row["filing_date"],
                filing_year=row["filing_year"],
                chunk_id=row["chunk_id"],
                text=row["text"],
                token_count=row["token_count"],
                embedding=[float(x) for x in emb],
            )

    buffer = []
    for row in rows:
        buffer.append(row)
        if len(buffer) >= BATCH_SIZE:
            yield from flush(buffer)
            buffer = []
    if buffer:
        yield from flush(buffer)


output_schema = StructType([
    StructField("ticker", StringType()),
    StructField("filing_date", StringType()),
    StructField("filing_year", StringType()),
    StructField("chunk_id", IntegerType()),
    StructField("text", StringType()),
    StructField("token_count", IntegerType()),
    StructField("embedding", ArrayType(FloatType())),
])


def main():
    spark = (
        SparkSession.builder
        .appName("03_embed")
        .master("spark://spark-master:7077")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    t0 = time.time()
    df = spark.read.parquet(IN)
    n = df.count()

    n_partitions = max(4, n // 500)
    df = df.repartition(n_partitions)
    print(f"Embedding {n} chunks across {n_partitions} partitions")

    embedded_rdd = df.rdd.mapPartitions(embed_partition)
    embedded = spark.createDataFrame(embedded_rdd, schema=output_schema)

    (embedded.write
        .mode("overwrite")
        .partitionBy("filing_year", "ticker")
        .parquet(OUT))

    elapsed = time.time() - t0
    print(f"\n=== 03_embed RESULTS ===")
    print(f"Chunks embedded:  {n}")
    print(f"Elapsed:          {elapsed:.2f}s")
    print(f"Throughput:       {n / elapsed:.1f} chunks/sec")
    print(f"========================\n")
    spark.stop()


if __name__ == "__main__":
    main()