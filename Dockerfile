FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 EVROUTE_DB=/data/evroute.sqlite EVROUTE_CACHE=/data/cache.sqlite EVROUTE_DEMO_BILLING=0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# train the production energy model at build time (~1 min); research experiments: `python -m evroute experiments`
RUN python -m evroute train
VOLUME /data
EXPOSE 8000
RUN useradd -m app && mkdir -p /data && chown -R app /data /app/artifacts
USER app
CMD ["uvicorn", "evroute.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--proxy-headers"]
