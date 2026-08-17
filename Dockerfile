FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt SETUP.md ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY scripts ./scripts
COPY src ./src
COPY app ./app
COPY reports ./reports

ENV PYTHONPATH=/app/src

CMD ["python", "scripts/train_final_lightgbm.py"]
