FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# model.joblib is a pickle: use the scikit-learn version recorded in models/*/config.json
RUN pip install --no-cache-dir scikit-learn==1.9.1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Official C-MAPSS test engines for the browser demo at / (checked by SHA-256, as in `make data`).
# They are downloaded at build time and are not part of the repository.
COPY scripts/download_data.py ./scripts/
RUN python scripts/download_data.py && rm data/raw/train_*.txt

# Served artifacts are produced by `make models` and copied in at build time.
# RUL_MODEL_DIR is the default subset; every endpoint also takes ?subset=FD002 (FD001 to FD004).
COPY models ./models

ENV RUL_MODEL_DIR=/app/models/FD001 \
    RUL_DEMO_DATA=/app/data/raw
EXPOSE 8000
CMD ["uvicorn", "rul.api:app", "--host", "0.0.0.0", "--port", "8000"]
