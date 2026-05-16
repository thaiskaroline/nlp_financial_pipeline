.PHONY: up down logs test lint seed-data run-pipeline clean status

# ─── Infrastructure ───────────────────────────────────────────────────────────
up:
	@echo "🚀 Subindo Financial NLP Pipeline..."
	docker compose up -d --build
	@sleep 10
	@$(MAKE) status

down:
	docker compose down -v

status:
	@echo "\n📊 Serviços:"
	@docker compose ps
	@echo "\n🌐 Endpoints:"
	@echo "  Streamlit   → http://localhost:8501"
	@echo "  FastAPI     → http://localhost:8000/docs"
	@echo "  Airflow     → http://localhost:8090  (admin/admin)"
	@echo "  Grafana     → http://localhost:3000  (admin/admin)"
	@echo "  Prometheus  → http://localhost:9090"
	@echo "  Spark UI    → http://localhost:4040"

logs:
	docker compose logs -f

logs-api:
	docker compose logs -f api

logs-spark:
	docker compose logs -f spark

# ─── Tests ────────────────────────────────────────────────────────────────────
test:
	@echo "🧪 Executando testes..."
	pip install pytest pytest-cov -q
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing
	@echo "📊 Relatório em htmlcov/index.html"

lint:
	@echo "🔍 Verificando código..."
	pip install ruff -q
	ruff check ingestion/ spark_jobs/ api/ tests/

# ─── Pipeline Manual ──────────────────────────────────────────────────────────
seed-data:
	@echo "🌱 Gerando dados sintéticos para os últimos 7 dias..."
	@for i in 1 2 3 4 5 6 7; do \
		DATE=$$(date -d "-$$i days" +%Y-%m-%d 2>/dev/null || date -v-$${i}d +%Y-%m-%d); \
		echo "  → Coletando $$DATE..."; \
		DELTA_LAKE_PATH=/tmp/delta-dev python ingestion/bronze_ingestion.py $$DATE; \
	done

run-bronze:
	DELTA_LAKE_PATH=/tmp/delta-dev python ingestion/bronze_ingestion.py

run-silver:
	DELTA_LAKE_PATH=/tmp/delta-dev python spark_jobs/bronze_to_silver.py

run-gold:
	DELTA_LAKE_PATH=/tmp/delta-dev python spark_jobs/silver_to_gold.py

run-pipeline:
	@$(MAKE) run-bronze
	@$(MAKE) run-silver
	@$(MAKE) run-gold
	@echo "✅ Pipeline completo!"

# ─── API ──────────────────────────────────────────────────────────────────────
api-dev:
	cd api && DELTA_LAKE_PATH=/tmp/delta-dev uvicorn main:app --reload --port 8000

# ─── Cleanup ──────────────────────────────────────────────────────────────────
clean:
	docker compose down -v --remove-orphans
	docker system prune -f
	rm -rf /tmp/delta-dev /tmp/hf_models htmlcov .coverage
