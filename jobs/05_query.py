"""
Demonstrate Parquet predicate pushdown / partition pruning.

Run:
    docker exec spark-master spark-submit /opt/spark/jobs/05_query.py

A query filtered to a single (filing_year, ticker) only reads that one partition
directory. Confirm with df.explain(True) — look for "PartitionFilters" near the
top of the physical plan.
"""
from pyspark.sql import SparkSession


def main():
    spark = (
        SparkSession.builder
        .appName("05_query")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet("/opt/spark/data/processed/03_embeddings")
    print(f"Total rows across all partitions: {df.count()}")

    # Filter to one ticker — only the AAPL/<year> partition should be read.
    aapl = df.filter("ticker = 'AAPL'")
    print(f"\nAAPL chunks: {aapl.count()}")
    aapl.select("ticker", "filing_date", "chunk_id", "token_count").show(5)

    print("\n=== Physical plan (look for PartitionFilters) ===")
    aapl.explain(True)

    spark.stop()


if __name__ == "__main__":
    main()
