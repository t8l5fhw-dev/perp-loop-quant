FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN pip install --no-cache-dir uv && \
    useradd --create-home --shell /bin/bash app

WORKDIR /app
COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src

RUN uv pip install --no-cache . && \
    mkdir -p /app/data /app/campaigns /app/runtime_state && \
    chown -R app:app /app

USER app
ENTRYPOINT ["perp-quant"]
CMD ["--help"]
