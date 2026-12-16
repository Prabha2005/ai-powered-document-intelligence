FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TMPDIR=/tmp \
    PORT=8000 \
    UVICORN_WORKERS=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home \
        --shell /usr/sbin/nologin appuser \
    && chmod 1777 /tmp

COPY --chown=10001:10001 app ./app

USER 10001:10001

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn app.api.main:app --host 0.0.0.0 --port \"$PORT\" --workers \"$UVICORN_WORKERS\""]
