# Stage 1: Build React + TypeScript + Tailwind SPA
FROM node:24-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Python slim runtime serving FastAPI + compiled SPA as non-root user
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Create non-root user
RUN useradd --create-home --shell /usr/sbin/nologin appuser

# Install lean production runtime dependencies (excludes Jupyter/plotting dev packages)
RUN pip install --no-cache-dir \
    pandas \
    numpy \
    scipy \
    scikit-learn \
    xgboost \
    fastapi \
    "uvicorn[standard]" \
    pyyaml \
    requests

COPY main.py ./
COPY docs/api.yml ./docs/api.yml
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Download latest EPL seasons, build features, and train pure-JSON ensemble during image build
RUN mkdir -p data/raw data/processed models_registry \
    && python main.py download \
    && python main.py features \
    && python main.py train \
    && rm -rf data/processed data/raw/seasons

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.web.app:app --host 0.0.0.0 --port ${PORT}"]
