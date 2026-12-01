FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m evroute experiments
EXPOSE 8000
CMD ["python", "-m", "evroute", "serve", "--host", "0.0.0.0", "--port", "8000"]
