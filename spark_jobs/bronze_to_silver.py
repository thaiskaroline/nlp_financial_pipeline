"""
Spark NLP Job — Bronze → Silver
=================================
Lê artigos da camada Bronze, aplica limpeza de texto,
deduplicação e análise de sentimento com Hugging Face Transformers.

Modelos suportados:
  - cardiffnlp/twitter-xlm-roberta-base-sentiment  (multilingual, recomendado)
  - nlptown/bert-base-multilingual-uncased-sentiment (5 estrelas)
  - pysentimiento/robertuito-sentiment-analysis      (PT-BR específico)

Saída (Silver): Parquet particionado por data com sentimento e scores.
"""

import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger("spark.silver")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DELTA_LAKE_PATH = os.getenv("DELTA_LAKE_PATH", "/data/delta")
NLP_MODEL_NAME = os.getenv("NLP_MODEL_NAME", "cardiffnlp/twitter-xlm-roberta-base-sentiment")
BRONZE_PATH = f"{DELTA_LAKE_PATH}/bronze/news"
SILVER_PATH = f"{DELTA_LAKE_PATH}/silver/news_sentiment"
MODEL_CACHE_DIR = "/tmp/hf_models"

# Mapeamento de labels para os dois modelos principais
LABEL_MAPS = {
    "cardiffnlp/twitter-xlm-roberta-base-sentiment": {
        "Negative": "negativo",
        "Neutral": "neutro",
        "Positive": "positivo",
    },
    "nlptown/bert-base-multilingual-uncased-sentiment": {
        "1 star": "negativo",
        "2 stars": "negativo",
        "3 stars": "neutro",
        "4 stars": "positivo",
        "5 stars": "positivo",
    },
    "pysentimiento/robertuito-sentiment-analysis": {
        "NEG": "negativo",
        "NEU": "neutro",
        "POS": "positivo",
    },
}


def clean_text(text: str) -> str:
    """Limpa texto para análise NLP."""
    import re
    if not text:
        return ""
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove caracteres especiais excessivos
    text = re.sub(r"[^\w\s\.,!?;:()\-áàãâéêíóõôúüçÁÀÃÂÉÊÍÓÕÔÚÜÇ]", " ", text)
    # Normaliza espaços
    text = re.sub(r"\s+", " ", text).strip()
    # Trunca para 512 tokens (limite BERT)
    return text[:512]


def build_input_text(title: str, description: str) -> str:
    """Combina título e descrição para análise."""
    title = clean_text(title or "")
    desc = clean_text(description or "")
    if desc:
        return f"{title}. {desc}"[:512]
    return title


def load_sentiment_model(model_name: str):
    """Carrega pipeline de sentiment analysis do Hugging Face."""
    from transformers import pipeline

    log.info(f"Carregando modelo: {model_name}")
    clf = pipeline(
        "text-classification",
        model=model_name,
        tokenizer=model_name,
        truncation=True,
        max_length=512,
        cache_dir=MODEL_CACHE_DIR,
        device=-1,  # CPU; use device=0 para GPU
    )
    log.info(f"✅ Modelo carregado: {model_name}")
    return clf


def analyze_batch(texts: list[str], classifier, label_map: dict) -> list[dict]:
    """Analisa um batch de textos."""
    results = []
    try:
        predictions = classifier(texts, batch_size=16)
        for pred in predictions:
            raw_label = pred["label"]
            score = round(float(pred["score"]), 4)
            sentiment = label_map.get(raw_label, "neutro")
            results.append({
                "sentiment": sentiment,
                "score": score,
                "raw_label": raw_label,
                "model": NLP_MODEL_NAME,
            })
    except Exception as e:
        log.error(f"Erro na análise de batch: {e}")
        # Fallback: neutro com score baixo
        results = [{"sentiment": "neutro", "score": 0.0, "raw_label": "error", "model": NLP_MODEL_NAME}] * len(texts)
    return results


def process_date(target_date: date, spark=None):
    """Processa artigos de uma data específica."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import FloatType, StringType, StructField, StructType

    if spark is None:
        spark = (
            SparkSession.builder.appName("NLP-Financial-Silver")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
            .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "4g"))
            .config("spark.sql.shuffle.partitions", "4")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")

    # ── Lê Bronze ─────────────────────────────────────────────────────────
    bronze_dir = (
        Path(BRONZE_PATH)
        / f"year={target_date.year}"
        / f"month={target_date.month:02d}"
        / f"day={target_date.day:02d}"
        / "articles.json"
    )

    if not bronze_dir.exists():
        log.warning(f"Bronze não encontrado: {bronze_dir}")
        return {"date": str(target_date), "processed": 0}

    log.info(f"Lendo Bronze: {bronze_dir}")
    df = spark.read.json(str(bronze_dir))

    original_count = df.count()
    log.info(f"Artigos lidos: {original_count}")

    # ── Limpeza e Deduplicação ─────────────────────────────────────────────
    df = (
        df
        .filter(F.col("title").isNotNull() & (F.length("title") > 10))
        .dropDuplicates(["id"])
        .dropDuplicates(["title"])
    )

    dedup_count = df.count()
    log.info(f"Após deduplicação: {dedup_count} (removidos: {original_count - dedup_count})")

    # Cria texto combinado para NLP
    df = df.withColumn(
        "nlp_input",
        F.concat_ws(
            ". ",
            F.coalesce(F.col("title"), F.lit("")),
            F.coalesce(F.col("description"), F.lit("")),
        ),
    )

    # ── Sentiment Analysis (Pandas UDF para eficiência) ───────────────────
    import pandas as pd
    from pyspark.sql.functions import pandas_udf

    sentiment_schema = StructType([
        StructField("sentiment", StringType()),
        StructField("score", FloatType()),
        StructField("raw_label", StringType()),
    ])

    @pandas_udf(sentiment_schema)
    def sentiment_udf(texts: pd.Series) -> pd.DataFrame:
        classifier = load_sentiment_model(NLP_MODEL_NAME)
        label_map = LABEL_MAPS.get(NLP_MODEL_NAME, {})

        results = []
        batch_size = 16
        text_list = texts.tolist()

        for i in range(0, len(text_list), batch_size):
            batch = [clean_text(t) for t in text_list[i : i + batch_size]]
            batch = [t if t else "sem texto" for t in batch]
            batch_results = analyze_batch(batch, classifier, label_map)
            results.extend(batch_results)

        return pd.DataFrame(
            [(r["sentiment"], r["score"], r["raw_label"]) for r in results],
            columns=["sentiment", "score", "raw_label"],
        )

    log.info("Aplicando análise de sentimento (pode demorar na 1ª execução para baixar o modelo)...")
    df_with_sentiment = df.withColumn("nlp_result", sentiment_udf(F.col("nlp_input")))
    df_silver = (
        df_with_sentiment
        .withColumn("sentiment", F.col("nlp_result.sentiment"))
        .withColumn("sentiment_score", F.col("nlp_result.score"))
        .withColumn("raw_label", F.col("nlp_result.raw_label"))
        .withColumn("nlp_model", F.lit(NLP_MODEL_NAME))
        .withColumn("processed_at", F.lit(datetime.utcnow().isoformat()))
        .withColumn("collection_date", F.lit(str(target_date)))
        .drop("nlp_result", "nlp_input")
    )

    # ── Escreve Silver ─────────────────────────────────────────────────────
    silver_out = (
        Path(SILVER_PATH)
        / f"year={target_date.year}"
        / f"month={target_date.month:02d}"
        / f"day={target_date.day:02d}"
    )
    silver_out.mkdir(parents=True, exist_ok=True)

    df_silver.write.mode("overwrite").parquet(str(silver_out))

    count = df_silver.count()
    sentiment_dist = (
        df_silver.groupBy("sentiment")
        .count()
        .collect()
    )
    dist = {row["sentiment"]: row["count"] for row in sentiment_dist}

    log.info(f"✅ Silver escrito: {count} artigos")
    log.info(f"   Distribuição: {dist}")

    return {
        "date": str(target_date),
        "processed": count,
        "sentiment_distribution": dist,
        "silver_path": str(silver_out),
    }


def main(target_date_str: Optional[str] = None):
    import json
    target_date = date.fromisoformat(target_date_str) if target_date_str else date.today()
    result = process_date(target_date)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(date_arg)
