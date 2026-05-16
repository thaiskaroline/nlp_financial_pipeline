"""
Streamlit Dashboard — Financial NLP
======================================
Visualiza insights de sentimento do mercado financeiro.
Consome a FastAPI do projeto.
"""

import os
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Financial NLP Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch(endpoint: str, params: dict = None):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            return None
        st.error(f"Erro na API: {e}")
        return None
    except Exception as e:
        st.error(f"Erro de conexão: {e}")
        return None


def mood_color(mood: str) -> str:
    return {"otimista": "#22c55e", "pessimista": "#ef4444", "neutro": "#94a3b8"}.get(mood, "#94a3b8")


def sentiment_badge(s: str) -> str:
    badges = {
        "positivo": "🟢 Positivo",
        "negativo": "🔴 Negativo",
        "neutro": "🟡 Neutro",
    }
    return badges.get(s, s)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=60)
    st.title("Financial NLP")
    st.caption("Análise de Sentimento do Mercado")

    st.divider()

    selected_date = st.date_input(
        "Data de análise",
        value=date.today(),
        max_value=date.today(),
        min_value=date.today() - timedelta(days=90),
    )

    time_range = st.slider("Série temporal (dias)", min_value=7, max_value=90, value=30, step=7)

    sentiment_filter = st.selectbox(
        "Filtrar notícias por",
        options=["todos", "positivo", "negativo", "neutro"],
        index=0,
    )

    article_limit = st.slider("Notícias por página", 5, 50, 10)

    st.divider()

    if st.button("🔄 Atualizar dados", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    # Health check
    health = fetch("/health")
    if health:
        st.success("API online ✅")
        avail = health.get("data_available", {})
        for layer, ok in avail.items():
            icon = "✅" if ok else "⚠️"
            st.caption(f"{icon} {layer.capitalize()}")
    else:
        st.error("API offline ❌")


# ─── Main Content ─────────────────────────────────────────────────────────────
st.title("📊 Sentimento do Mercado Financeiro Brasileiro")
st.caption(f"Data selecionada: {selected_date.strftime('%d/%m/%Y')}")

# ── Row 1: Daily KPIs ─────────────────────────────────────────────────────────
daily = fetch("/sentimento", {"data": str(selected_date)})

if daily:
    mood = daily.get("market_mood", "neutro")
    mood_emoji = {"otimista": "🟢", "pessimista": "🔴", "neutro": "🟡"}.get(mood, "⚪")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Humor do Mercado", f"{mood_emoji} {mood.title()}")
    with col2:
        ratio = daily.get("sentiment_ratio", 0)
        st.metric("Índice de Sentimento", f"{ratio:+.3f}", delta=f"{ratio:+.1%}")
    with col3:
        st.metric("📰 Total Notícias", daily.get("total_articles", 0))
    with col4:
        pos = daily.get("positive_count", 0)
        total = daily.get("total_articles", 1)
        st.metric("🟢 Positivas", pos, f"{pos/total:.0%}")
    with col5:
        neg = daily.get("negative_count", 0)
        st.metric("🔴 Negativas", neg, f"-{neg/total:.0%}", delta_color="inverse")

    # Donut chart dos sentimentos do dia
    st.divider()
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.subheader("Distribuição do Dia")
        pie_data = {
            "Sentimento": ["Positivo", "Neutro", "Negativo"],
            "Count": [
                daily.get("positive_count", 0),
                daily.get("neutral_count", 0),
                daily.get("negative_count", 0),
            ],
        }
        fig_pie = px.pie(
            pie_data,
            names="Sentimento",
            values="Count",
            hole=0.5,
            color="Sentimento",
            color_discrete_map={"Positivo": "#22c55e", "Neutro": "#94a3b8", "Negativo": "#ef4444"},
        )
        fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280, showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.subheader(f"Série Temporal — {time_range} dias")
        series = fetch("/serie-temporal", {"dias": time_range})
        if series:
            df_series = pd.DataFrame(series)
            df_series["date"] = pd.to_datetime(df_series["date"])
            df_series = df_series.sort_values("date")

            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=df_series["date"], y=df_series["positive"],
                name="Positivo", fill="tozeroy",
                line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.15)",
            ))
            fig_ts.add_trace(go.Scatter(
                x=df_series["date"], y=df_series["negative"],
                name="Negativo", fill="tozeroy",
                line=dict(color="#ef4444"), fillcolor="rgba(239,68,68,0.15)",
            ))
            fig_ts.add_trace(go.Scatter(
                x=df_series["date"], y=df_series["neutral"],
                name="Neutro", line=dict(color="#94a3b8", dash="dot"),
            ))
            fig_ts.update_layout(
                height=280,
                margin=dict(t=10, b=30, l=30, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                xaxis_title=None,
                yaxis_title="Nº de Notícias",
                hovermode="x unified",
            )
            st.plotly_chart(fig_ts, use_container_width=True)
        else:
            st.info("Sem dados de série temporal disponíveis.")

else:
    st.warning(
        f"⚠️ Sem dados processados para {selected_date}. "
        "Execute o pipeline Airflow ou rode manualmente os scripts."
    )

# ── Row 2: Sentiment Ratio Line + Sources ─────────────────────────────────────
if daily:
    st.divider()
    col_c, col_d = st.columns([3, 2])

    with col_c:
        st.subheader("📈 Índice de Sentimento (ratio)")
        series = fetch("/serie-temporal", {"dias": time_range})
        if series:
            df_s = pd.DataFrame(series)
            df_s["date"] = pd.to_datetime(df_s["date"])
            df_s = df_s.sort_values("date")

            fig_ratio = go.Figure()
            fig_ratio.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig_ratio.add_hline(y=0.2, line_dash="dot", line_color="#22c55e", opacity=0.4, annotation_text="Otimista")
            fig_ratio.add_hline(y=-0.2, line_dash="dot", line_color="#ef4444", opacity=0.4, annotation_text="Pessimista")

            colors = ["#22c55e" if v >= 0 else "#ef4444" for v in df_s["sentiment_ratio"]]
            fig_ratio.add_trace(go.Bar(
                x=df_s["date"],
                y=df_s["sentiment_ratio"],
                marker_color=colors,
                name="Índice",
            ))
            fig_ratio.update_layout(
                height=280,
                margin=dict(t=10, b=30, l=40, r=10),
                yaxis_title="Ratio",
                xaxis_title=None,
                showlegend=False,
            )
            st.plotly_chart(fig_ratio, use_container_width=True)

    with col_d:
        st.subheader("📰 Sentimento por Fonte")
        sources = fetch("/fontes", {"data": str(selected_date)})
        if sources:
            df_src = pd.DataFrame(sources[:8])
            fig_src = px.bar(
                df_src,
                x="article_count",
                y="source",
                color="dominant_sentiment",
                orientation="h",
                color_discrete_map={"positivo": "#22c55e", "negativo": "#ef4444", "neutro": "#94a3b8"},
                labels={"article_count": "Artigos", "source": ""},
            )
            fig_src.update_layout(
                height=280,
                margin=dict(t=10, b=10, l=10, r=10),
                showlegend=True,
                legend=dict(title="Sentimento"),
            )
            st.plotly_chart(fig_src, use_container_width=True)
        else:
            st.info("Sem dados de fontes disponíveis.")

# ── Row 3: Article Table ───────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Notícias do Dia")

params = {"data": str(selected_date), "limite": article_limit}
if sentiment_filter != "todos":
    params["sentimento"] = sentiment_filter

articles = fetch("/noticias", params)
if articles:
    for art in articles:
        with st.container():
            sent = art.get("sentiment", "neutro")
            score = art.get("sentiment_score", 0)
            badge = sentiment_badge(sent)

            cols = st.columns([6, 1, 1])
            with cols[0]:
                title = art.get("title", "")
                url = art.get("url", "#")
                if url and url != "#":
                    st.markdown(f"**[{title}]({url})**")
                else:
                    st.markdown(f"**{title}**")
                meta = []
                if art.get("source"):
                    meta.append(f"📰 {art['source']}")
                if art.get("published_at"):
                    try:
                        dt = datetime.fromisoformat(art["published_at"].replace("Z", "+00:00"))
                        meta.append(f"🕐 {dt.strftime('%d/%m %H:%M')}")
                    except Exception:
                        pass
                if meta:
                    st.caption(" · ".join(meta))
            with cols[1]:
                st.markdown(f"<small>{badge}</small>", unsafe_allow_html=True)
            with cols[2]:
                bar_color = "#22c55e" if sent == "positivo" else "#ef4444" if sent == "negativo" else "#94a3b8"
                st.progress(score, text=f"{score:.2f}")

        st.divider()
else:
    st.info("Sem notícias disponíveis para os filtros selecionados.")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.caption(
    "💡 Dados processados por Spark Structured Streaming + "
    "cardiffnlp/twitter-xlm-roberta-base-sentiment · "
    "Armazenado em Delta Lake"
)
