# CPU-only image for Render (and any other Docker host: Railway, Fly.io, Cloud Run, HF Spaces).
#
# One image, two apps. Choose with the APP environment variable:
#   APP=api        REST API (FastAPI), docs at /docs, health check at /health   (default)
#   APP=streamlit  web app (Streamlit), health check at /_stcore/health
#
# Optional settings for small machines (Render free = 512 MB RAM):
#   TAGGER_DATASETS=stackoverflow   serve only these datasets (default: all)
#   TAGGER_MODELS=ml                serve only these models (default: ml,dl)
#
# Try it locally:
#   docker build -t paper-tagger .
#   docker run -p 10000:10000 paper-tagger                                   # API  -> http://localhost:10000/docs
#   docker run -p 10000:10000 -e APP=streamlit paper-tagger                  # web app -> http://localhost:10000
#   docker run -p 10000:10000 -e TAGGER_MODELS=ml paper-tagger               # what Render free runs
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # models are in the image: never try to download anything at runtime
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    # keep memory and CPU use low on small instances
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    TOKENIZERS_PARALLELISM=false \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    APP=api \
    PORT=10000

WORKDIR /app

# Dependencies first, so code changes don't reinstall them. The CPU build of PyTorch
# (~200 MB) instead of the multi-GB CUDA build.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
USER app

# Render sends traffic to $PORT (10000 unless you set it).
EXPOSE 10000
CMD ["sh", "-c", "if [ \"$APP\" = streamlit ]; then exec streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true; else exec uvicorn api:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips='*'; fi"]
