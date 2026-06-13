"""
Ingest raw 10-K HTML files into Spark, partition by filing year.

Run:
    docker exec spark-master spark-submit /opt/spark/jobs/01_ingest.py

Reads:  /opt/spark/data/raw/*.html
Writes: /opt/spark/data/processed/01_filings/   (Parquet, partitioned by filing_year)
"""
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_extract, length, col

RAW = "/opt/spark/data/raw"
OUT = "/opt/spark/data/processed/01_filings"


def main():
    spark = (
        SparkSession.builder
        .appName("01_ingest")
        .master("spark://spark-master:7077")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    t0 = time.time()

    # wholeTextFiles loads (path, content) per file — one row per filing.
    rdd = spark.sparkContext.wholeTextFiles(f"{RAW}/*.html", minPartitions=8)
    df = rdd.toDF(["filepath", "html"])

    # Extract metadata from filename: TICKER_YYYY-MM-DD.html
    df = (df
        .withColumn("filename", regexp_extract("filepath", r"([^/]+\.html)$", 1))
        .withColumn("ticker", regexp_extract("filename", r"^([A-Z]+)_", 1))
        .withColumn("filing_date", regexp_extract("filename", r"_(\d{4}-\d{2}-\d{2})", 1))
        .withColumn("filing_year", regexp_extract("filename", r"_(\d{4})", 1))
        .withColumn("html_bytes", length("html"))
        .drop("filepath")
    )

    df.cache()
    n = df.count()
    print(f"Ingested {n} filings in {time.time() - t0:.2f}s")
    df.select("ticker", "filing_date", "filing_year", "html_bytes").show(10, truncate=False)

    (df.write
       .mode("overwrite")
       .partitionBy("filing_year")
       .parquet(OUT))

    print(f"Wrote {n} filings to {OUT}")
    spark.stop()


if __name__ == "__main__":
    main()
