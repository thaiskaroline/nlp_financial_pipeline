"""
FastAPI — Financial NLP API
=============================
Endpoints:
  GET /sentimento?data=YYYY-MM-DD         → Sentimento agregado do dia
  GET /noticias?sentimento=negativo&limite=10 → Artigos filtrados por sentimento
  GET /serie-temporal?dias=30             → Série temporal de sentimento
  GET /fontes?data=YYYY-MM-DD             → Sentimento por fonte jornalística
  GET /resumo-semanal?semana=YYYY-MM-DD   → Resumo da semana
  GET /health                             → Health check
  GET /metrics                            → Métricas Prometheus
"""

import json
import logging
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")

DELTA_LAKE_PATH = os.getenv("DELTA_LAKE_PATH", "/data/delta")
GOLD_PATH = f"{DELTA_LAKE_PATH}/gold"
SILVER_PATH = f"{DELTA_LAKE_PATH}/silver/news_sentiment"

# ─── Prometheus Metrics ───────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "nlp_api_requests_total",
    "Total requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "nlp_api_request_duration_seconds",
    "Request duration",
    ["endpoint"],
)
ARTICLES_SERVED = Counter("nlp_api_articles_served_total", "Articles served")
LAST_PIPELINE_RUN = Gauge("nlp_pipeline_last_run_timestamp", "Last pipeline run Unix timestamp")


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────
class DailySentiment(BaseModel):
    date: str
    total_articles: int
    positive_count: int
    negative_count: int
    neutral_count: int
    avg_score: float
    sentiment_ratio: float
    market_mood: Literal["otimista", "pessimista", "neutro"]
    processed_at: Optional[str] = None


class Article(BaseModel):
    id: Optional[str] = None
    title: str
    description: Optional[str] = None
    source: Optional[str] = None
    url: Optional[str] = None
    published_at: Optional[str] = None
    sentiment: str
    sentiment_score: float
    collection_date: str


class TimeSeriesPoint(BaseModel):
    date: str
    positive: int
    negative: int
    neutral: int
    total: int
    sentiment_ratio: float
    market_mood: str


class SourceSentiment(BaseModel):
    source: str
    article_count: int
    positive: int
    negative: int
    neutral: int
    dominant_sentiment: str
    avg_score: float


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    data_available: dict


# ─── Data Access Layer ────────────────────────────────────────────────────────
class DeltaLakeReader:
    """Lê dados do Delta Lake (Parquet) sem dependência do Spark."""

    def _read_parquet_dir(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        files = list(path.glob("**/*.parquet"))
        if not files:
            return []
        table = pq.read_table([str(f) for f in files])
        return table.to_pydict()

    def _rows_from_dict(self, d: dict) -> list[dict]:
        if not d:
            return []
        keys = list(d.keys())
        n = len(d[keys[0]])
        return [{k: d[k][i] for k in keys} for i in range(n)]

    def get_daily_sentiment(self, target_date: date) -> Optional[DailySentiment]:
        path = Path(GOLD_PATH) / "daily_sentiment" / f"date={target_date}"
        data = self._read_parquet_dir(path)
        rows = self._rows_from_dict(data)
        if not rows:
            return None
        r = rows[0]
        return DailySentiment(
            date=str(target_date),
            total_articles=int(r.get("total_articles", 0)),
            positive_count=int(r.get("positive_count", 0)),
            negative_count=int(r.get("negative_count", 0)),
            neutral_count=int(r.get("neutral_count", 0)),
            avg_score=round(float(r.get("avg_score", 0.0)), 4),
            sentiment_ratio=round(float(r.get("sentiment_ratio", 0.0)), 4),
            market_mood=r.get("market_mood", "neutro"),
            processed_at=r.get("processed_at"),
        )

    def get_articles(
        self,
        target_date: date,
        sentiment: Optional[str] = None,
        limit: int = 20,
    ) -> list[Article]:
        path = (
            Path(SILVER_PATH)
            / f"year={target_date.year}"
            / f"month={target_date.month:02d}"
            / f"day={target_date.day:02d}"
        )
        data = self._read_parquet_dir(path)
        rows = self._rows_from_dict(data)
        if not rows:
            return []

        if sentiment:
            rows = [r for r in rows if r.get("sentiment") == sentiment]

        # Ordena por score desc
        rows.sort(key=lambda x: float(x.get("sentiment_score", 0)), reverse=True)
        rows = rows[:limit]

        articles = []
        for r in rows:
            articles.append(
                Article(
                    id=r.get("id"),
                    title=r.get("title", ""),
                    description=r.get("description"),
                    source=r.get("source"),
                    url=r.get("url"),
                    published_at=r.get("published_at"),
                    sentiment=r.get("sentiment", "neutro"),
                    sentiment_score=round(float(r.get("sentiment_score", 0)), 4),
                    collection_date=str(target_date),
                )
            )
        return articles

    def get_time_series(self, days: int = 30) -> list[TimeSeriesPoint]:
        results = []
        end_date = date.today()
        start_date = end_date - timedelta(days=days - 1)
        current = start_date

        while current <= end_date:
            path = Path(GOLD_PATH) / "daily_sentiment" / f"date={current}"
            data = self._read_parquet_dir(path)
            rows = self._rows_from_dict(data)
            if rows:
                r = rows[0]
                results.append(
                    TimeSeriesPoint(
                        date=str(current),
                        positive=int(r.get("positive_count", 0)),
                        negative=int(r.get("negative_count", 0)),
                        neutral=int(r.get("neutral_count", 0)),
                        total=int(r.get("total_articles", 0)),
                        sentiment_ratio=round(float(r.get("sentiment_ratio", 0)), 4),
                        market_mood=r.get("market_mood", "neutro"),
                    )
                )
            current += timedelta(days=1)

        return results

    def get_source_sentiment(self, target_date: date) -> list[SourceSentiment]:
        path = Path(GOLD_PATH) / "source_sentiment" / f"date={target_date}"
        data = self._read_parquet_dir(path)
        rows = self._rows_from_dict(data)

        results = []
        for r in rows:
            results.append(
                SourceSentiment(
                    source=r.get("source", ""),
                    article_count=int(r.get("article_count", 0)),
                    positive=int(r.get("positive", 0)),
                    negative=int(r.get("negative", 0)),
                    neutral=int(r.get("neutral", 0)),
                    dominant_sentiment=r.get("dominant_sentiment", "neutro"),
                    avg_score=round(float(r.get("avg_score", 0)), 4),
                )
            )
        results.sort(key=lambda x: x.article_count, reverse=True)
        return results

    def check_data_availability(self) -> dict:
        today = date.today()
        availability = {}
        for layer in ["bronze", "silver", "gold"]:
            if layer == "bronze":
                p = (
                    Path(DELTA_LAKE_PATH) / "bronze" / "news"
                    / f"year={today.year}"
                    / f"month={today.month:02d}"
                    / f"day={today.day:02d}"
                )
            elif layer == "silver":
                p = (
                    Path(SILVER_PATH)
                    / f"year={today.year}"
                    / f"month={today.month:02d}"
                    / f"day={today.day:02d}"
                )
            else:
                p = Path(GOLD_PATH) / "daily_sentiment" / f"date={today}"
            availability[layer] = p.exists()
        return availability


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Financial NLP API",
    description="Análise de sentimento de notícias financeiras brasileiras",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

reader = DeltaLakeReader()


# ─── Middleware: timing + metrics ─────────────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    endpoint = request.url.path
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
    return response


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["infra"])
def health():
    return HealthResponse(
        status="ok",
        timestamp=datetime.utcnow().isoformat(),
        data_available=reader.check_data_availability(),
    )


@app.get("/metrics", tags=["infra"])
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/sentimento", response_model=DailySentiment, tags=["análise"])
def get_daily_sentiment(
    data: Optional[str] = Query(
        default=None,
        description="Data no formato YYYY-MM-DD. Padrão: hoje.",
        example="2024-01-15",
    )
):
    """
    Retorna o sentimento agregado do mercado para uma data específica.

    - **market_mood**: `otimista` | `neutro` | `pessimista`
    - **sentiment_ratio**: Índice de -1 (muito negativo) a +1 (muito positivo)
    """
    target = date.fromisoformat(data) if data else date.today()
    result = reader.get_daily_sentiment(target)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Sem dados processados para {target}. Execute o pipeline primeiro.",
        )
    return result


@app.get("/noticias", response_model=list[Article], tags=["análise"])
def get_articles(
    data: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    sentimento: Optional[Literal["positivo", "negativo", "neutro"]] = Query(
        default=None, description="Filtrar por sentimento"
    ),
    limite: int = Query(default=20, ge=1, le=100, description="Máximo de resultados"),
):
    """
    Retorna artigos filtrados por sentimento e/ou data.
    Ordenados por score de confiança (maior primeiro).
    """
    target = date.fromisoformat(data) if data else date.today()
    articles = reader.get_articles(target, sentiment=sentimento, limit=limite)
    if not articles:
        raise HTTPException(
            status_code=404,
            detail=f"Sem artigos para data={target} sentimento={sentimento}",
        )
    ARTICLES_SERVED.inc(len(articles))
    return articles


@app.get("/serie-temporal", response_model=list[TimeSeriesPoint], tags=["análise"])
def get_time_series(
    dias: int = Query(default=30, ge=1, le=90, description="Número de dias retroativos"),
):
    """
    Série temporal de sentimento dos últimos N dias.
    Ideal para construir gráficos de tendência.
    """
    series = reader.get_time_series(days=dias)
    if not series:
        raise HTTPException(status_code=404, detail="Sem dados de série temporal disponíveis.")
    return series


@app.get("/fontes", response_model=list[SourceSentiment], tags=["análise"])
def get_source_sentiment(
    data: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
):
    """Sentimento agregado por fonte jornalística para uma data."""
    target = date.fromisoformat(data) if data else date.today()
    sources = reader.get_source_sentiment(target)
    if not sources:
        raise HTTPException(status_code=404, detail=f"Sem dados de fontes para {target}.")
    return sources


@app.get("/resumo", tags=["análise"])
def get_summary(
    data: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
):
    """Resumo completo do dia: sentimento + top artigos + fontes."""
    target = date.fromisoformat(data) if data else date.today()

    sentiment = reader.get_daily_sentiment(target)
    top_positive = reader.get_articles(target, sentiment="positivo", limit=5)
    top_negative = reader.get_articles(target, sentiment="negativo", limit=5)
    sources = reader.get_source_sentiment(target)[:5]

    if not sentiment:
        raise HTTPException(status_code=404, detail=f"Sem dados para {target}.")

    return {
        "date": str(target),
        "daily_sentiment": sentiment,
        "top_positive_news": top_positive,
        "top_negative_news": top_negative,
        "top_sources": sources,
    }
