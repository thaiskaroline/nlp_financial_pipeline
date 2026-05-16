"""
NewsAPI → Delta Lake Bronze Layer
==================================
Coleta notícias financeiras brasileiras via NewsAPI e persiste
na camada Bronze do Delta Lake, particionada por data.

Suporta modo real (NewsAPI key) e modo simulado (dados sintéticos
para desenvolvimento sem API key).
"""

import hashlib
import json
import logging
import os
import random
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("ingestion.bronze")

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
DELTA_LAKE_PATH = os.getenv("DELTA_LAKE_PATH", "/data/delta")
BRONZE_PATH = f"{DELTA_LAKE_PATH}/bronze/news"

QUERIES = [
    "mercado financeiro Brasil",
    "bolsa de valores Ibovespa",
    "economia brasileira inflação",
    "Banco Central Brasil taxa juros",
    "dólar real câmbio",
    "petróleo Petrobras",
    "Vale mineração commodities",
    "startup fintech Brasil",
]

SOURCES_PTBR = [
    "Valor Econômico",
    "InfoMoney",
    "Exame",
    "Bloomberg Brasil",
    "Reuters Brasil",
    "Folha de S.Paulo",
    "G1 Economia",
    "UOL Economia",
]

SYNTHETIC_HEADLINES = [
    ("Ibovespa fecha em alta de 1,2% impulsionado por ações de commodities", "positivo"),
    ("Banco Central mantém Selic em 10,75% ao ano em decisão unânime", "neutro"),
    ("Inflação acima do esperado preocupa mercado e pressiona juros futuros", "negativo"),
    ("Petrobras anuncia dividendos extraordinários e ações disparam 4%", "positivo"),
    ("Crise fiscal provoca queda do real frente ao dólar; moeda atinge R$5,40", "negativo"),
    ("Vale registra lucro recorde no trimestre com alta no preço do minério", "positivo"),
    ("Risco fiscal elevado faz investidores estrangeiros reduzirem posições no Brasil", "negativo"),
    ("Startups de fintech captam R$800 milhões em rodada série B no 1º trimestre", "positivo"),
    ("Desemprego cai para 7,8% e mercado de trabalho surpreende analistas", "positivo"),
    ("Governo anuncia corte de gastos de R$25 bilhões para 2025", "neutro"),
    ("Inadimplência cresce 0,3pp e atinge maior nível desde 2020", "negativo"),
    ("Banco central dos EUA eleva juros e pressiona mercados emergentes", "negativo"),
    ("Exportações batem recorde histórico puxadas por agronegócio", "positivo"),
    ("Reforma tributária avança no Congresso após acordo político", "positivo"),
    ("Queda nas commodities derruba Ibovespa e preocupa analistas", "negativo"),
    ("Fitch mantém nota de crédito do Brasil com perspectiva estável", "neutro"),
    ("PIB cresce 2,9% no ano, acima das expectativas do mercado", "positivo"),
    ("Seca severa no Centro-Oeste ameaça safra de soja e pressiona preços", "negativo"),
    ("Nubank supera 100 milhões de clientes e mira expansão na América Latina", "positivo"),
    ("CVM investiga possível manipulação de mercado em ações small caps", "negativo"),
]


class NewsIngestion:
    def __init__(self, target_date: Optional[date] = None):
        self.target_date = target_date or date.today()
        self.output_path = (
            Path(BRONZE_PATH)
            / f"year={self.target_date.year}"
            / f"month={self.target_date.month:02d}"
            / f"day={self.target_date.day:02d}"
        )
        self.output_path.mkdir(parents=True, exist_ok=True)

    def _deduplicate(self, articles: list[dict]) -> list[dict]:
        seen = set()
        unique = []
        for a in articles:
            key = hashlib.md5(a["title"].encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                unique.append(a)
        return unique

    def _collect_real(self) -> list[dict]:
        """Coleta via NewsAPI (requer API key válida)."""
        try:
            from newsapi import NewsApiClient
        except ImportError:
            log.error("newsapi-python não instalado: pip install newsapi-python")
            return []

        client = NewsApiClient(api_key=NEWSAPI_KEY)
        articles = []
        from_dt = self.target_date - timedelta(days=1)

        for query in QUERIES:
            log.info(f"Coletando query: '{query}'")
            try:
                response = client.get_everything(
                    q=query,
                    language="pt",
                    from_param=from_dt.isoformat(),
                    to=self.target_date.isoformat(),
                    sort_by="relevancy",
                    page_size=20,
                )
                for article in response.get("articles", []):
                    if not article.get("title") or article["title"] == "[Removed]":
                        continue
                    articles.append(
                        {
                            "id": hashlib.md5(article["title"].encode()).hexdigest(),
                            "title": article["title"],
                            "description": article.get("description", ""),
                            "content": article.get("content", ""),
                            "source": article.get("source", {}).get("name", ""),
                            "author": article.get("author", ""),
                            "url": article.get("url", ""),
                            "published_at": article.get("publishedAt", ""),
                            "query": query,
                            "collected_at": datetime.now(timezone.utc).isoformat(),
                            "collection_date": self.target_date.isoformat(),
                        }
                    )
                # Respeita rate limit (100 req/dia)
                time.sleep(0.5)
            except Exception as e:
                log.warning(f"Erro na query '{query}': {e}")

        return self._deduplicate(articles)

    def _collect_synthetic(self) -> list[dict]:
        """Gera dados sintéticos para desenvolvimento sem API key."""
        log.warning("Modo SINTÉTICO ativo — NEWSAPI_KEY não configurada")
        articles = []
        random.seed(int(self.target_date.strftime("%Y%m%d")))

        # Gera entre 40-80 artigos por dia
        n = random.randint(40, 80)
        chosen = random.choices(SYNTHETIC_HEADLINES, k=n)

        for i, (title, expected_sentiment) in enumerate(chosen):
            ts = datetime(
                self.target_date.year,
                self.target_date.month,
                self.target_date.day,
                random.randint(6, 22),
                random.randint(0, 59),
                tzinfo=timezone.utc,
            )
            source = random.choice(SOURCES_PTBR)
            # Adiciona ligeira variação ao título
            suffix_options = [
                "", "", "",
                ", diz analista",
                ", aponta relatório",
                "; veja detalhes",
                " — especialistas divergem",
            ]
            full_title = title + random.choice(suffix_options)
            articles.append(
                {
                    "id": hashlib.md5(f"{full_title}{i}".encode()).hexdigest(),
                    "title": full_title,
                    "description": f"Análise completa sobre {full_title.lower()}.",
                    "content": (
                        f"Em análise publicada nesta {ts.strftime('%A')}, especialistas do "
                        f"mercado financeiro comentaram sobre {title.lower()}. "
                        f"Segundo fonte do setor, os dados indicam tendência de curto prazo. "
                        f"Investidores devem acompanhar os próximos indicadores econômicos."
                    ),
                    "source": source,
                    "author": f"Redação {source}",
                    "url": f"https://example.com/news/{hashlib.md5(full_title.encode()).hexdigest()[:8]}",
                    "published_at": ts.isoformat(),
                    "query": random.choice(QUERIES),
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                    "collection_date": self.target_date.isoformat(),
                    "_synthetic": True,
                    "_expected_sentiment": expected_sentiment,
                }
            )

        return self._deduplicate(articles)

    def run(self) -> dict:
        log.info(f"Iniciando coleta para {self.target_date}")

        if NEWSAPI_KEY and NEWSAPI_KEY != "your_newsapi_key_here":
            articles = self._collect_real()
            mode = "real"
        else:
            articles = self._collect_synthetic()
            mode = "synthetic"

        if not articles:
            log.warning("Nenhum artigo coletado!")
            return {"date": str(self.target_date), "count": 0, "mode": mode}

        # Salva em JSON particionado por data
        out_file = self.output_path / "articles.json"
        with open(out_file, "w", encoding="utf-8") as f:
            for article in articles:
                f.write(json.dumps(article, ensure_ascii=False) + "\n")

        # Grava metadata da coleta
        meta = {
            "collection_date": self.target_date.isoformat(),
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "article_count": len(articles),
            "mode": mode,
            "queries": QUERIES if mode == "real" else [],
            "output_path": str(out_file),
        }
        with open(self.output_path / "_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        log.info(f"✅ {len(articles)} artigos salvos em {out_file} [modo={mode}]")
        return meta


def main(target_date_str: Optional[str] = None):
    if target_date_str:
        target_date = date.fromisoformat(target_date_str)
    else:
        target_date = date.today()

    ingestion = NewsIngestion(target_date)
    result = ingestion.run()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(date_arg)
