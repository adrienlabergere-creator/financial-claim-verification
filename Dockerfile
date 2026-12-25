FROM python:3.12-slim

WORKDIR /app
ENV HF_HOME=/app/.cache PYTHONUNBUFFERED=1

COPY requirements-demo.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-demo.txt

COPY . .
RUN python -m data.scripts.download_finqa && python -m data.scripts.build_claims > /dev/null \
 && python -m src.download_models

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
