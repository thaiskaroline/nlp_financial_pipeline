"""
Testes unitários — NLP Financial Pipeline
==========================================
Cobre:
  - bronze_ingestion: geração de dados sintéticos, deduplicação
  - bronze_to_silver: limpeza de texto, mapeamento de labels
  - silver_to_gold: cálculo de métricas, market_mood
  - API: schemas, lógica de filtragem

Execução:
    pytest tests/ -v
    pytest tests/ -v --cov=. --cov-report=html
"""

import hashlib
import json
import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "ingestion"))
sys.path.insert(0, str(Path(__file__).parent.parent / "spark_jobs"))


# ─── Bronze Ingestion ──────────────────────────────────────────────────────────
class TestBronzeIngestion:
    def setup_method(self):
        """Configura diretório temporário para cada teste."""
        self.tmpdir = tempfile.mkdtemp()
        os.environ["DELTA_LAKE_PATH"] = self.tmpdir
        # Reimporta para pegar novo env
        if "bronze_ingestion" in sys.modules:
            del sys.modules["bronze_ingestion"]

    def test_synthetic_data_generated(self):
        """Verifica que dados sintéticos são gerados quando sem API key."""
        from bronze_ingestion import NewsIngestion

        os.environ["NEWSAPI_KEY"] = ""
        ingestion = NewsIngestion(date(2024, 1, 15))
        articles = ingestion._collect_synthetic()

        assert len(articles) > 0
        assert len(articles) >= 40
        assert len(articles) <= 80

    def test_synthetic_article_structure(self):
        """Verifica estrutura dos artigos sintéticos."""
        from bronze_ingestion import NewsIngestion

        ingestion = NewsIngestion(date(2024, 1, 15))
        articles = ingestion._collect_synthetic()

        required_fields = ["id", "title", "source", "published_at", "collection_date"]
        for article in articles[:5]:
            for field in required_fields:
                assert field in article, f"Campo '{field}' ausente"
            assert len(article["id"]) == 32  # MD5 hex
            assert article["collection_date"] == "2024-01-15"

    def test_deduplication_removes_duplicates(self):
        """Verifica que títulos duplicados são removidos."""
        from bronze_ingestion import NewsIngestion

        ingestion = NewsIngestion(date.today())
        articles = [
            {"title": "Ibovespa sobe 2%", "id": "abc1"},
            {"title": "Ibovespa sobe 2%", "id": "abc2"},  # duplicate title
            {"title": "Dólar cai frente ao real", "id": "def1"},
        ]
        # id dedup
        deduped = ingestion._deduplicate(articles)
        titles = [a["title"] for a in deduped]
        assert len(deduped) == len(set(titles))

    def test_deterministic_synthetic_by_date(self):
        """Mesma data deve produzir os mesmos dados sintéticos."""
        from bronze_ingestion import NewsIngestion

        d = date(2024, 3, 20)
        a1 = NewsIngestion(d)._collect_synthetic()
        a2 = NewsIngestion(d)._collect_synthetic()

        assert [a["id"] for a in a1] == [a["id"] for a in a2]

    def test_run_creates_output_file(self):
        """run() deve criar o arquivo JSON de saída."""
        from bronze_ingestion import NewsIngestion

        ingestion = NewsIngestion(date(2024, 1, 15))
        result = ingestion.run()

        assert result["count"] > 0
        out_file = Path(result["output_path"])
        assert out_file.exists()
        lines = out_file.read_text().strip().split("\n")
        assert len(lines) == result["count"]

    def test_run_creates_metadata_file(self):
        """run() deve criar arquivo de metadata."""
        from bronze_ingestion import NewsIngestion

        ingestion = NewsIngestion(date(2024, 1, 15))
        ingestion.run()

        meta_file = ingestion.output_path / "_metadata.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text())
        assert "article_count" in meta
        assert "collection_date" in meta


# ─── Text Cleaning (Silver) ────────────────────────────────────────────────────
class TestTextCleaning:
    def test_clean_text_removes_urls(self):
        from bronze_to_silver import clean_text

        text = "Ibovespa sobe 2% https://example.com/noticias mais informações"
        result = clean_text(text)
        assert "https://" not in result
        assert "Ibovespa sobe 2%" in result

    def test_clean_text_normalizes_whitespace(self):
        from bronze_to_silver import clean_text

        text = "Texto  com   espaços    extras"
        result = clean_text(text)
        assert "  " not in result
        assert result == "Texto com espaços extras"

    def test_clean_text_truncates_at_512(self):
        from bronze_to_silver import clean_text

        long_text = "palavra " * 200
        result = clean_text(long_text)
        assert len(result) <= 512

    def test_clean_text_handles_empty(self):
        from bronze_to_silver import clean_text

        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_text_preserves_portuguese(self):
        from bronze_to_silver import clean_text

        text = "Inflação, câmbio e juros afetam a economia brasileira"
        result = clean_text(text)
        assert "câmbio" in result
        assert "inflação" in result.lower() or "Inflação" in result

    def test_build_input_text_combines_fields(self):
        from bronze_to_silver import build_input_text

        result = build_input_text("Título", "Descrição complementar")
        assert "Título" in result
        assert "Descrição" in result

    def test_build_input_text_handles_missing_description(self):
        from bronze_to_silver import build_input_text

        result = build_input_text("Só o título", None)
        assert result == "Só o título"


# ─── Label Mapping (Silver) ────────────────────────────────────────────────────
class TestLabelMapping:
    def test_cardiffnlp_label_mapping(self):
        from bronze_to_silver import LABEL_MAPS

        mapping = LABEL_MAPS["cardiffnlp/twitter-xlm-roberta-base-sentiment"]
        assert mapping["Positive"] == "positivo"
        assert mapping["Negative"] == "negativo"
        assert mapping["Neutral"] == "neutro"

    def test_nlptown_label_mapping(self):
        from bronze_to_silver import LABEL_MAPS

        mapping = LABEL_MAPS["nlptown/bert-base-multilingual-uncased-sentiment"]
        # 1-2 stars = negativo
        assert mapping["1 star"] == "negativo"
        assert mapping["2 stars"] == "negativo"
        # 3 stars = neutro
        assert mapping["3 stars"] == "neutro"
        # 4-5 stars = positivo
        assert mapping["4 stars"] == "positivo"
        assert mapping["5 stars"] == "positivo"

    def test_robertuito_label_mapping(self):
        from bronze_to_silver import LABEL_MAPS

        mapping = LABEL_MAPS["pysentimiento/robertuito-sentiment-analysis"]
        assert mapping["POS"] == "positivo"
        assert mapping["NEG"] == "negativo"
        assert mapping["NEU"] == "neutro"

    def test_analyze_batch_fallback_on_error(self):
        from bronze_to_silver import analyze_batch

        mock_classifier = MagicMock(side_effect=RuntimeError("model error"))
        results = analyze_batch(["texto"], mock_classifier, {})
        assert len(results) == 1
        assert results[0]["sentiment"] == "neutro"
        assert results[0]["score"] == 0.0


# ─── Gold Aggregations ────────────────────────────────────────────────────────
class TestGoldAggregations:
    def test_market_mood_logic(self):
        """Valida a lógica de market_mood baseada no sentiment_ratio."""
        # Simula a lógica do Silver → Gold sem Spark
        def market_mood(positive: int, negative: int, total: int) -> str:
            ratio = (positive - negative) / total
            if ratio > 0.2:
                return "otimista"
            elif ratio < -0.2:
                return "pessimista"
            return "neutro"

        assert market_mood(40, 10, 100) == "otimista"   # ratio = 0.3
        assert market_mood(10, 40, 100) == "pessimista"  # ratio = -0.3
        assert market_mood(30, 25, 100) == "neutro"      # ratio = 0.05
        assert market_mood(25, 30, 100) == "neutro"      # ratio = -0.05

    def test_sentiment_ratio_boundary(self):
        """Testa exatamente nos limites do ratio."""
        def market_mood(ratio: float) -> str:
            if ratio > 0.2:
                return "otimista"
            elif ratio < -0.2:
                return "pessimista"
            return "neutro"

        assert market_mood(0.2) == "neutro"    # exatamente no limite
        assert market_mood(0.201) == "otimista"
        assert market_mood(-0.2) == "neutro"   # exatamente no limite
        assert market_mood(-0.201) == "pessimista"


# ─── API Data Layer ────────────────────────────────────────────────────────────
class TestApiDataLayer:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ["DELTA_LAKE_PATH"] = self.tmpdir

    def test_reader_returns_none_for_missing_date(self):
        """DeltaLakeReader deve retornar None para data sem dados."""
        sys.path.insert(0, str(Path(__file__).parent.parent / "api"))
        from main import DeltaLakeReader

        reader = DeltaLakeReader()
        result = reader.get_daily_sentiment(date(2020, 1, 1))
        assert result is None

    def test_reader_articles_returns_empty_for_missing_date(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "api"))
        from main import DeltaLakeReader

        reader = DeltaLakeReader()
        articles = reader.get_articles(date(2020, 1, 1))
        assert articles == []

    def test_availability_check_returns_dict(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "api"))
        from main import DeltaLakeReader

        reader = DeltaLakeReader()
        avail = reader.check_data_availability()
        assert "bronze" in avail
        assert "silver" in avail
        assert "gold" in avail

    def test_time_series_returns_empty_list_no_data(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "api"))
        from main import DeltaLakeReader

        reader = DeltaLakeReader()
        series = reader.get_time_series(days=7)
        assert isinstance(series, list)


# ─── Integration Smoke Test ────────────────────────────────────────────────────
class TestIntegration:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ["DELTA_LAKE_PATH"] = self.tmpdir

    def test_full_bronze_pipeline(self):
        """Testa coleta sintética ponta a ponta até o arquivo Bronze."""
        os.environ["NEWSAPI_KEY"] = ""
        if "bronze_ingestion" in sys.modules:
            del sys.modules["bronze_ingestion"]
        from bronze_ingestion import NewsIngestion

        target = date(2024, 6, 15)
        result = NewsIngestion(target).run()

        assert result["mode"] == "synthetic"
        assert result["count"] > 0

        out = Path(result["output_path"])
        articles = [json.loads(l) for l in out.read_text().strip().split("\n")]
        assert len(articles) == result["count"]

        # Valida campos obrigatórios
        for art in articles:
            assert "id" in art
            assert "title" in art
            assert len(art["title"]) > 0

    def test_expected_sentiments_in_synthetic_data(self):
        """Verifica que dados sintéticos têm sentimentos esperados anotados."""
        if "bronze_ingestion" in sys.modules:
            del sys.modules["bronze_ingestion"]
        from bronze_ingestion import NewsIngestion

        ingestion = NewsIngestion(date(2024, 1, 1))
        articles = ingestion._collect_synthetic()

        sentiments = {a.get("_expected_sentiment") for a in articles}
        assert "positivo" in sentiments
        assert "negativo" in sentiments
        assert "neutro" in sentiments
