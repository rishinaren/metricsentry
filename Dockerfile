# MetricSentry image: the package plus Spark, Airflow, MLflow, Kafka client.
# Java is needed for PySpark's local execution engine.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless procps curl \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PYTHONUNBUFFERED=1

WORKDIR /opt/metricsentry

# Install CPU torch first (kept off the default index to avoid CUDA wheels).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && pip install --no-cache-dir \
        "pyspark==3.5.1" pyarrow mlflow "apache-airflow==2.10.3" kafka-python-ng

COPY . .

# Default: run the streaming scorer. Overridden per-service in docker-compose.
CMD ["python", "-m", "metricsentry.streaming.spark_scorer", \
     "--model-dir", "/opt/metricsentry_work/models/serving", "--mode", "continuous"]
