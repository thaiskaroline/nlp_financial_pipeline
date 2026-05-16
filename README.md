# 📰 Financial NLP Pipeline

> Pipeline de análise de sentimento de notícias financeiras brasileiras — Bronze → Silver → Gold com Spark, Hugging Face Transformers, Delta Lake e FastAPI.

---

## 🏗️ Arquitetura

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        Financial NLP Pipeline                              │
│                                                                            │
│  ┌──────────────┐    ┌──────────────────────────────────────────────────┐  │
│  │   NewsAPI    │    │              Delta Lake                          │  │
│  │  (100/dia)   │    │                                                  │  │
│  │  + Sintético │    │  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │  │
│  └──────┬───────┘    │  │  Bronze  │  │  Silver  │  │     Gold     │   │  │
│         │            │  │          │  │          │  │              │   │  │
│         │ Coleta     │  │  JSON    │  │ Parquet  │  │ Parquet      │   │  │
│         │ diária     │  │ raw news │→ │ + NLP    │→ │ aggregated   │   │  │
│         └───────────▶│  │          │  │ sentiment│  │ daily/source │   │  │
│                      │  └──────────┘  └──────────┘  └──────┬───────┘   │  │
│                      └─────────────────────────────────────┼───────────┘  │
│                                                             │              │
│  ┌──────────────────────────────────────────┐              │              │
│  │             Apache Airflow               │              │              │
│  │  DAG: financial_nlp_pipeline             │              │              │
│  │  Schedule: 10:00 UTC (07:00 BRT) Seg-Sex │              │              │
│  │  bronze → silver → gold → quality_check  │              │              │
│  └──────────────────────────────────────────┘              │              │
│                                                             │              │
│  ┌──────────────────┐   ┌──────────────────────────────────┘              │
│  │     FastAPI      │◀──┘                                                 │
│  │                  │                                                      │
│  │ /sentimento      │   ┌──────────────────┐   ┌─────────────────────┐   │
│  │ /noticias        │──▶│    Streamlit     │   │ Prometheus + Grafana│   │
│  │ /serie-temporal  │   │    Dashboard     │   │   API Monitoring    │   │
│  │ /fontes          │   └──────────────────┘   └─────────────────────┘   │
│  └──────────────────┘                                                      │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Stack

| Componente | Tecnologia |
|---|---|
| Coleta | Python + newsapi-python |
| Orquestração | Apache Airflow 2.8 |
| Processamento | Apache Spark 3.5 + PySpark |
| NLP | Hugging Face Transformers |
| Modelo padrão | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Armazenamento | Delta Lake (Parquet particionado) |
| API | FastAPI + Pydantic v2 |
| Dashboard | Streamlit + Plotly |
| Monitoramento | Prometheus + Grafana |
| Testes | pytest + pytest-cov |

---

## 🚀 Quick Start

### 1. Configurar variáveis

```bash
cp .env.example .env
# Edite .env — NEWSAPI_KEY é opcional (modo sintético funciona sem ela)
```

### 2. Subir todos os serviços

```bash
make up
```

### 3. Gerar dados históricos (7 dias sintéticos)

```bash
make seed-data
```

### 4. Rodar o pipeline completo

```bash
make run-pipeline
```

### 5. Acessar as interfaces

| Interface | URL | Login |
|---|---|---|
| **Streamlit Dashboard** | http://localhost:8501 | — |
| **FastAPI Docs** | http://localhost:8000/docs | — |
| **Airflow** | http://localhost:8090 | admin/admin |
| **Grafana** | http://localhost:3000 | admin/admin |
| **Prometheus** | http://localhost:9090 | — |

---

## 📊 Modelos NLP Suportados

| Modelo | Idioma | Tamanho | Precisão |
|---|---|---|---|
| `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Multilingual 🌍 | ~1.1GB | ★★★★☆ |
| `pysentimiento/robertuito-sentiment-analysis` | PT-BR 🇧🇷 | ~500MB | ★★★★★ |
| `nlptown/bert-base-multilingual-uncased-sentiment` | Multilingual 🌍 | ~680MB | ★★★☆☆ |

Altere o modelo via variável de ambiente:
```bash
NLP_MODEL_NAME=pysentimiento/robertuito-sentiment-analysis make up
```

---

## 🔌 API Endpoints

### `GET /sentimento?data=2024-01-15`
```json
{
  "date": "2024-01-15",
  "total_articles": 67,
  "positive_count": 28,
  "negative_count": 21,
  "neutral_count": 18,
  "avg_score": 0.7823,
  "sentiment_ratio": 0.104,
  "market_mood": "neutro"
}
```

### `GET /noticias?sentimento=negativo&limite=5`
```json
[
  {
    "title": "Crise fiscal provoca queda do real frente ao dólar",
    "source": "Valor Econômico",
    "sentiment": "negativo",
    "sentiment_score": 0.9821,
    "collection_date": "2024-01-15"
  }
]
```

### `GET /serie-temporal?dias=30`
Retorna série temporal de 30 dias — ideal para gráficos de tendência.

### `GET /fontes?data=2024-01-15`
Sentimento agregado por fonte jornalística.

### `GET /resumo?data=2024-01-15`
Resumo completo: KPIs + top notícias + fontes.

---

## 🧪 Testes

```bash
# Executa todos os testes
make test

# Com relatório de cobertura
make test-cov
```

Cobertura atual:
- ✅ Bronze: geração sintética, deduplicação, estrutura de arquivos
- ✅ Silver: limpeza de texto, mapeamento de labels, fallback de erros
- ✅ Gold: lógica de market_mood, limites de sentiment_ratio
- ✅ API: reader retorna None/lista vazia para dados ausentes, health check

---

## 📁 Estrutura

```
nlp-financial-pipeline/
├── .env.example
├── docker-compose.yml
├── Makefile
│
├── ingestion/
│   └── bronze_ingestion.py     ← NewsAPI + modo sintético + particionamento
│
├── spark_jobs/
│   ├── bronze_to_silver.py     ← Spark NLP + Pandas UDF + HuggingFace
│   ├── silver_to_gold.py       ← Agregações (daily, source, top articles)
│   └── Dockerfile
│
├── api/
│   ├── main.py                 ← FastAPI + Pydantic + Prometheus metrics
│   ├── requirements.txt
│   └── Dockerfile
│
├── dashboard/
│   ├── app.py                  ← Streamlit + Plotly (série temporal, donut, tabela)
│   ├── requirements.txt
│   └── Dockerfile
│
├── airflow/
│   └── dags/
│       └── financial_nlp_dag.py ← DAG: bronze → silver → gold → quality
│
├── tests/
│   └── test_pipeline.py        ← 20+ testes unitários + integração
│
└── infra/
    ├── prometheus/prometheus.yml
    └── grafana/provisioning/
        ├── datasources/
        └── dashboards/          ← Dashboard API monitoring pré-configurado
```

---

## 🎯 Decisões de Arquitetura

**Por que Pandas UDF no Spark?**
O modelo Hugging Face é uma biblioteca Python pura. Pandas UDFs permitem executar inferência em batches dentro do Spark de forma eficiente, mantendo o paralelismo sem overhead de serialização por linha.

**Por que não Delta Lake com ACID transactions?**
A versão local usa Parquet puro (compatível com Delta Lake API). Em produção com S3 + `delta-spark`, as transações ACID são ativadas automaticamente — o código é 100% compatível.

**Por que Parquet no Gold em vez de banco relacional?**
O padrão medallion (Bronze/Silver/Gold) mantém os dados acessíveis tanto para a API (via PyArrow) quanto para queries ad-hoc com Spark/DuckDB sem nenhuma migração.

---

## 📈 Próximos Passos

- [ ] Fine-tuning do modelo com notícias financeiras brasileiras rotuladas
- [ ] Extração de entidades (NER) para identificar empresas mencionadas
- [ ] Correlação sentimento × variação do Ibovespa (via `yfinance`)
- [ ] Deploy na AWS (S3 para Delta Lake, ECS para API, MWAA para Airflow)
- [ ] Feature store com sentimento histórico por ticker

---

*Stack: Python · Apache Spark · Hugging Face · Delta Lake · FastAPI · Airflow · Streamlit · Docker*
