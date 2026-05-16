"""
Airflow DAG — Financial NLP Pipeline
=======================================
Executa diariamente às 07:00 BRT (10:00 UTC):

  bronze_ingestion  →  spark_silver  →  spark_gold  →  data_quality_check

Cada task é idempotente — pode ser reexecutada sem duplicar dados.
"""

import json
import logging
import os
import subprocess
import sys
from datetime import date, datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

log = logging.getLogger(__name__)

DELTA_LAKE_PATH = os.getenv("DELTA_LAKE_PATH", "/data/delta")

default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


# ─── Task Functions ───────────────────────────────────────────────────────────
def task_bronze_ingestion(execution_date=None, **kwargs):
    """Coleta notícias e salva na camada Bronze."""
    sys.path.insert(0, "/opt/airflow/ingestion")
    from bronze_ingestion import main as ingest

    target_date = (execution_date or datetime.utcnow()).date()
    log.info(f"[bronze] Iniciando coleta para {target_date}")

    result = ingest(str(target_date))
    log.info(f"[bronze] Resultado: {json.dumps(result)}")

    if result.get("count", 0) == 0:
        # Não levanta erro — pode ser feriado/fim de semana
        log.warning("[bronze] Nenhum artigo coletado. Pipeline continua.")

    return result


def task_spark_silver(execution_date=None, **kwargs):
    """Roda job Spark de Bronze → Silver (NLP + sentimento)."""
    sys.path.insert(0, "/opt/airflow/spark_jobs")

    target_date = (execution_date or datetime.utcnow()).date()
    log.info(f"[silver] Processando sentimento para {target_date}")

    # Tenta importar PySpark diretamente; fallback para subprocess
    try:
        from bronze_to_silver import process_date
        result = process_date(target_date)
    except ImportError:
        log.warning("[silver] PySpark não disponível no worker — usando subprocess")
        proc = subprocess.run(
            ["python", "/opt/airflow/spark_jobs/bronze_to_silver.py", str(target_date)],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Spark Silver falhou:\n{proc.stderr}")
        result = json.loads(proc.stdout.strip().split("\n")[-1])

    log.info(f"[silver] Resultado: {json.dumps(result, default=str)}")
    return result


def task_spark_gold(execution_date=None, **kwargs):
    """Roda job Spark de Silver → Gold (agregações)."""
    sys.path.insert(0, "/opt/airflow/spark_jobs")

    target_date = (execution_date or datetime.utcnow()).date()
    log.info(f"[gold] Gerando agregações para {target_date}")

    try:
        from silver_to_gold import process_date
        result = process_date(target_date)
    except ImportError:
        proc = subprocess.run(
            ["python", "/opt/airflow/spark_jobs/silver_to_gold.py", str(target_date)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Spark Gold falhou:\n{proc.stderr}")
        result = json.loads(proc.stdout.strip().split("\n")[-1])

    log.info(f"[gold] Resultado: {json.dumps(result, default=str)}")
    return result


def task_data_quality(execution_date=None, **kwargs):
    """Verifica qualidade dos dados após o pipeline."""
    from pathlib import Path

    target_date = (execution_date or datetime.utcnow()).date()

    checks = {}

    # Bronze: existe e tem artigos?
    bronze_path = (
        Path(DELTA_LAKE_PATH) / "bronze" / "news"
        / f"year={target_date.year}"
        / f"month={target_date.month:02d}"
        / f"day={target_date.day:02d}"
        / "articles.json"
    )
    checks["bronze_exists"] = bronze_path.exists()
    if checks["bronze_exists"]:
        lines = bronze_path.read_text().strip().split("\n")
        checks["bronze_count"] = len([l for l in lines if l.strip()])

    # Silver: existe?
    silver_path = (
        Path(DELTA_LAKE_PATH) / "silver" / "news_sentiment"
        / f"year={target_date.year}"
        / f"month={target_date.month:02d}"
        / f"day={target_date.day:02d}"
    )
    checks["silver_exists"] = silver_path.exists()

    # Gold: existe?
    gold_path = Path(DELTA_LAKE_PATH) / "gold" / "daily_sentiment" / f"date={target_date}"
    checks["gold_exists"] = gold_path.exists()

    log.info(f"[quality] Checks para {target_date}: {json.dumps(checks)}")

    failed = [k for k, v in checks.items() if not v]
    if failed:
        # Alerta mas não falha — dados podem ser de fim de semana
        log.warning(f"[quality] Checks com falha: {failed}")
    else:
        log.info("[quality] ✅ Todos os checks passaram")

    return checks


# ─── DAG ──────────────────────────────────────────────────────────────────────
with DAG(
    dag_id="financial_nlp_pipeline",
    description="Pipeline diário: NewsAPI → Bronze → Silver (NLP) → Gold → API",
    default_args=default_args,
    schedule_interval="0 10 * * 1-5",  # Seg-Sex às 10:00 UTC (07:00 BRT)
    catchup=False,
    max_active_runs=1,
    tags=["nlp", "financial", "spark", "delta-lake"],
) as dag:

    dag.doc_md = """
    ## Financial NLP Pipeline

    Pipeline diário de análise de sentimento de notícias financeiras.

    **Fluxo:**
    1. `bronze_ingestion`: Coleta notícias via NewsAPI (ou sintéticas)
    2. `spark_silver`: Análise de sentimento com Hugging Face Transformers
    3. `spark_gold`: Agrega métricas (daily, source, top articles)
    4. `data_quality`: Valida que os dados chegaram em todas as camadas

    **Configuração:**
    - `NEWSAPI_KEY`: variável de ambiente com a chave da NewsAPI
    - `NLP_MODEL_NAME`: modelo HuggingFace (default: twitter-xlm-roberta)
    - `DELTA_LAKE_PATH`: caminho base do Delta Lake
    """

    t1 = PythonOperator(
        task_id="bronze_ingestion",
        python_callable=task_bronze_ingestion,
        doc_md="Coleta notícias financeiras e salva na camada Bronze do Delta Lake.",
    )

    t2 = PythonOperator(
        task_id="spark_silver",
        python_callable=task_spark_silver,
        execution_timeout=timedelta(hours=2),
        doc_md="Aplica NLP (sentiment analysis) e escreve na camada Silver.",
    )

    t3 = PythonOperator(
        task_id="spark_gold",
        python_callable=task_spark_gold,
        execution_timeout=timedelta(minutes=30),
        doc_md="Cria agregações analíticas na camada Gold.",
    )

    t4 = PythonOperator(
        task_id="data_quality_check",
        python_callable=task_data_quality,
        doc_md="Verifica integridade dos dados em todas as camadas.",
    )

    t1 >> t2 >> t3 >> t4
