# FinBuddy production image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Run as an unprivileged user
RUN useradd --create-home --uid 10001 finbuddy

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=finbuddy:finbuddy . .
RUN mkdir -p /app/data && chown finbuddy:finbuddy /app/data

USER finbuddy
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen(f\"http://localhost:{os.getenv('PORT', '8501')}/api/health\", timeout=4).status == 200 else 1)"

# Secrets are provided at runtime (--env-file / platform secrets), never baked into the image.
# Hosting platforms such as Render pass the port to listen on in $PORT.
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
