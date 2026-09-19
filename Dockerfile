# AI-Native 6G Network Control Center — runs anywhere Docker runs, CPU only.
#
# Build:  docker build -t ai-native-6g .
# Run:    docker run --rm -p 8501:8501 ai-native-6g
# Open:   http://localhost:8501
#
# The image is self-contained: the CC-BY-4.0 Zenodo dataset and the 18 trained
# checkpoints are committed to the repository, so there is no download step and no
# "demo mode" — the container serves the same real results as the paper.
FROM python:3.12-slim

# curl is used by the container HEALTHCHECK below.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

# Requirements first so the ~200 MB torch layer is cached across code edits.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a non-root user. Hugging Face Spaces runs containers as uid 1000 and needs a
# writable HOME for Streamlit's config, so create one explicitly rather than relying
# on the platform.
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser
ENV HOME=/home/appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/_stcore/health" || exit 1

# Shell form so $PORT expands: Render, Railway and Fly inject it; Spaces uses 7860.
CMD streamlit run dashboard/app.py \
      --server.port "${PORT}" \
      --server.address 0.0.0.0 \
      --server.headless true \
      --browser.gatherUsageStats false
