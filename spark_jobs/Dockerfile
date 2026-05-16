FROM bitnami/spark:3.5.0

USER root

# Python dependencies
RUN pip install --no-cache-dir \
    delta-spark==3.0.0 \
    transformers==4.36.0 \
    torch==2.1.0 \
    sentencepiece==0.1.99 \
    pandas==2.1.4 \
    pyarrow==14.0.2 \
    newsapi-python==0.2.7

WORKDIR /app
COPY . .

ENV PYTHONPATH="/app"
ENV TRANSFORMERS_CACHE="/tmp/hf_models"

CMD ["python", "bronze_to_silver.py"]
