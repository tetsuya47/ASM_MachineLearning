FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY src/asm_ml /app/src/asm_ml
COPY configs /app/configs

CMD ["python", "-c", "from asm_ml.config.loader import load_config; load_config('/app/configs')"]
