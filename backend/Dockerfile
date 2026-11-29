FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd -m -u 1000 user && chown -R user /app
USER user

EXPOSE 7860
# One worker keeps a single copy of the embedding model in memory; threads serve concurrent requests
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
