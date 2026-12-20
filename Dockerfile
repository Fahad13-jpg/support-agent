# GEMINI_API_KEY and ADMIN_TOKEN are supplied when the container runs, never stored in the image.
FROM python:3.11-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent ./agent
RUN mkdir -p data/models && python -c "from agent.embed import embed; embed(['warm'])"
COPY app.py ./
COPY web ./web
COPY data/tenants ./data/tenants
RUN chown -R app data
USER app
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
