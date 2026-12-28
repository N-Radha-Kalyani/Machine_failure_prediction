FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 1000 appuser

ENV HOME=/home/appuser \
    PATH=/home/appuser/.local/bin:$PATH

COPY --chown=appuser:appuser app.py ./app.py

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
