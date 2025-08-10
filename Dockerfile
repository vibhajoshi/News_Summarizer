FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ python3-dev build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Set cache environment variables first
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
ENV HF_HOME=/app/.cache/huggingface
ENV PYTHONUNBUFFERED=1

# Create cache directory with correct permissions
RUN mkdir -p /app/.cache/huggingface && \
    chmod -R 777 /app/.cache

# Install Python dependencies first
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    python -m nltk.downloader punkt && \
    python -m nltk.downloader stopwords

# Copy application code
COPY . .

# Clean up build tools
RUN apt-get purge -y --auto-remove gcc g++ python3-dev build-essential

# Run as non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Increase Gunicorn timeout and add preload
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--timeout", "120", "--preload", "app:app"]