FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/jev

WORKDIR /app

# 去掉前面多余的 jev/
COPY vllm-dep/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY data.py /app/jev/data.py
COPY templates/qwen3_5_jev.jinja /app/jev/templates/qwen3_5_jev.jinja
COPY vllm-dep/app.py /app/jev/vllm-dep/app.py

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "/app/jev/vllm-dep", "--host", "0.0.0.0", "--port", "8000"]