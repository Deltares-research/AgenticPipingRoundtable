FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# Editable install keeps the package under /app/src, which the data paths are resolved from.
RUN pip install --no-cache-dir -e ".[deep,app]"

# Source documents, the experimental workbook, case.json and the prebuilt .cache/evidence-index
# are baked in so the app can load them; mount them as volumes instead if they change often.
COPY data ./data
COPY case.json ./case.json
COPY .cache ./.cache

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
# Azure OpenAI settings and APP_PASSWORD come from the environment, never from the image.
CMD ["streamlit", "run", "src/agentic_piping/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
