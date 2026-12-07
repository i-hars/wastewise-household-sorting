FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    WW_DATA=/app/data

WORKDIR /app
COPY pyproject.toml README.md ./
COPY agent ./agent
COPY eval ./eval
COPY kb ./kb
COPY rag ./rag
COPY service ./service
COPY vision ./vision

ARG INSTALL_MODELS=true
RUN python -m pip install --no-cache-dir . && \
    if [ "$INSTALL_MODELS" = "true" ]; then \
      python -m pip install --no-cache-dir '.[rag,vision]'; \
    fi

EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]

