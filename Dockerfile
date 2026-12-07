# KAROLIN UNIVERSALIS — image CPU de reproduction (tests, mesures CPU, service int8 de L2, serveur MCP).
# Construction :  docker build -t karolin-cpu .
# Tests :         docker run --rm karolin-cpu
# La mémoire réelle (knowledge/karolin.db, ~2 Go) et les poids ne sont pas dans l'image : les reconstruire
# (python -m karolin.kb.build) ou les monter (-v $PWD/knowledge:/app/knowledge). Sans elle, les tests qui la
# lisent sont sautés proprement.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements/ requirements/
RUN pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

CMD ["python", "-m", "pytest", "-q", "tests", "-o", "tmp_path_retention_policy=none", "-rs"]
