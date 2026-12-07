FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
# primero lo que define dependencias, para aprovechar la cache de capas
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install .

# etapa de pruebas
FROM base AS dev
RUN pip install ".[dev]"
COPY tests/ tests/
CMD ["pytest", "-v"]

# etapa que regenera figuras y tablas (el informe se monta como volumen)
FROM base AS runtime
ENTRYPOINT ["psi-lab1"]
