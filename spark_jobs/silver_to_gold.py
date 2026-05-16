"""
Spark Job — Silver → Gold
===========================
Cria agregações analíticas da camada Gold:

  gold/daily_sentiment   → Sentimento médio por dia (série temporal)
  gold/source_sentiment  → Sentimento por fonte jornalística
  gold/hourly_sentiment  → Distribuição intraday
  gold/top_articles      → Top artigos por sentimento extremo
  gold/weekly_summary    → Resumo semanal (executado aos domingos)
"""

import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

log = logging.getLogger("spark.gold")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DELTA_LAKE_PATH = os.getenv("DELTA_LAKE_PATH", "/data/delta")
SILVER_PATH = f"{DELTA_LAKE_PATH}/silver/news_sentiment"
GOLD_PATH = f"{DELTA_LAKE_PATH}/gold"


def build_spark():
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder.appName("NLP-Financial-Gold")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def load_silver_range(spark, start_date: date, end_date: date):
    """Carrega Silver de um intervalo de datas."""
    from pyspark.sql import functions as F

    paths = []
    current = start_date
    while current <= end_date:
        p = (
            Path(SILVER_PATH)
            / f"year={current.year}"
            / f"month={current.month:02d}"
            / f"day={current.day:02d}"
        )
        if p.exists():
            paths.append(str(p))
        current += timedelta(days=1)

    if not paths:
        log.warning(f"Nenhum dado Silver encontrado entre {start_date} e {end_date}")
        return None

    df = spark.read.parquet(*paths)
    return df


def build_daily_sentiment(df, target_date: date, spark):
    """Agrega sentimento por dia — série temporal principal."""
    from pyspark.sql import functions as F

    daily = (
        df.filter(F.col("collection_date") == str(target_date))
        .groupBy("collection_date")
        .agg(
            F.count("*").alias("total_articles"),
            F.avg("sentiment_score").alias("avg_score"),
            F.sum(F.when(F.col("sentiment") == "positivo", 1).otherwise(0)).alias("positive_count"),
            F.sum(F.when(F.col("sentiment") == "negativo", 1).otherwise(0)).alias("negative_count"),
            F.sum(F.when(F.col("sentiment") == "neutro", 1).otherwise(0)).alias("neutral_count"),
        )
        .withColumn(
            "sentiment_ratio",
            F.round(
                (F.col("positive_count") - F.col("negative_count")) / F.col("total_articles"),
                4,
            ),
        )
        .withColumn(
            "market_mood",
            F.when(F.col("sentiment_ratio") > 0.2, "otimista")
            .when(F.col("sentiment_ratio") < -0.2, "pessimista")
            .otherwise("neutro"),
        )
        .withColumn("processed_at", F.lit(datetime.utcnow().isoformat()))
    )

    out = Path(GOLD_PATH) / "daily_sentiment"
    out.mkdir(parents=True, exist_ok=True)
    daily.write.mode("overwrite").parquet(str(out / f"date={target_date}"))
    log.info(f"✅ daily_sentiment escrito para {target_date}")
    return daily.collect()


def build_source_sentiment(df, target_date: date):
    """Agrega sentimento por fonte jornalística."""
    from pyspark.sql import functions as F

    by_source = (
        df.filter(F.col("collection_date") == str(target_date))
        .filter(F.col("source").isNotNull() & (F.length("source") > 0))
        .groupBy("source", "collection_date")
        .agg(
            F.count("*").alias("article_count"),
            F.avg("sentiment_score").alias("avg_score"),
            F.sum(F.when(F.col("sentiment") == "positivo", 1).otherwise(0)).alias("positive"),
            F.sum(F.when(F.col("sentiment") == "negativo", 1).otherwise(0)).alias("negative"),
            F.sum(F.when(F.col("sentiment") == "neutro", 1).otherwise(0)).alias("neutral"),
        )
        .withColumn(
            "dominant_sentiment",
            F.when(
                F.col("positive") > F.greatest("negative", "neutral"),
                F.lit("positivo"),
            )
            .when(
                F.col("negative") > F.greatest("positive", "neutral"),
                F.lit("negativo"),
            )
            .otherwise(F.lit("neutro")),
        )
        .orderBy(F.col("article_count").desc())
    )

    out = Path(GOLD_PATH) / "source_sentiment"
    out.mkdir(parents=True, exist_ok=True)
    by_source.write.mode("overwrite").parquet(str(out / f"date={target_date}"))
    log.info(f"✅ source_sentiment escrito para {target_date}")


def build_top_articles(df, target_date: date, n: int = 20):
    """Top artigos com sentimento mais extremo (alta confiança)."""
    from pyspark.sql import functions as F

    # Top positivos
    top_positive = (
        df.filter(
            (F.col("collection_date") == str(target_date))
            & (F.col("sentiment") == "positivo")
        )
        .orderBy(F.col("sentiment_score").desc())
        .limit(n)
        .withColumn("rank_category", F.lit("top_positive"))
    )

    # Top negativos (maior score de negatividade)
    top_negative = (
        df.filter(
            (F.col("collection_date") == str(target_date))
            & (F.col("sentiment") == "negativo")
        )
        .orderBy(F.col("sentiment_score").desc())
        .limit(n)
        .withColumn("rank_category", F.lit("top_negative"))
    )

    top_articles = top_positive.unionByName(top_negative, allowMissingColumns=True)

    out = Path(GOLD_PATH) / "top_articles"
    out.mkdir(parents=True, exist_ok=True)
    top_articles.write.mode("overwrite").parquet(str(out / f"date={target_date}"))
    log.info(f"✅ top_articles escrito para {target_date}")


def build_weekly_summary(spark, end_date: date):
    """Resumo semanal — executado aos domingos."""
    from pyspark.sql import functions as F

    start_date = end_date - timedelta(days=6)
    df = load_silver_range(spark, start_date, end_date)
    if df is None:
        return

    weekly = (
        df.groupBy("collection_date", "sentiment")
        .agg(
            F.count("*").alias("count"),
            F.avg("sentiment_score").alias("avg_score"),
        )
        .orderBy("collection_date", "sentiment")
    )

    out = Path(GOLD_PATH) / "weekly_summary"
    out.mkdir(parents=True, exist_ok=True)
    weekly.write.mode("overwrite").parquet(str(out / f"week_ending={end_date}"))
    log.info(f"✅ weekly_summary escrito para semana até {end_date}")


def process_date(target_date: date, spark=None):
    if spark is None:
        spark = build_spark()
        spark.sparkContext.setLogLevel("WARN")

    silver_path = (
        Path(SILVER_PATH)
        / f"year={target_date.year}"
        / f"month={target_date.month:02d}"
        / f"day={target_date.day:02d}"
    )
    if not silver_path.exists():
        log.warning(f"Silver não encontrado: {silver_path}")
        return {"date": str(target_date), "status": "skipped"}

    df = spark.read.parquet(str(silver_path))
    df.cache()

    daily_rows = build_daily_sentiment(df, target_date, spark)
    build_source_sentiment(df, target_date)
    build_top_articles(df, target_date)

    # Resumo semanal às domingos
    if target_date.weekday() == 6:
        build_weekly_summary(spark, target_date)

    df.unpersist()

    daily_summary = {}
    if daily_rows:
        r = daily_rows[0]
        daily_summary = {
            "total_articles": r["total_articles"],
            "market_mood": r["market_mood"],
            "sentiment_ratio": float(r["sentiment_ratio"]),
            "positive": r["positive_count"],
            "negative": r["negative_count"],
            "neutral": r["neutral_count"],
        }

    return {"date": str(target_date), "status": "success", **daily_summary}


def main(target_date_str: Optional[str] = None):
    target_date = date.fromisoformat(target_date_str) if target_date_str else date.today()
    result = process_date(target_date)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(date_arg)
