# Laboratorio 1 · Procesamiento de Señales e Imágenes (13318)

[![CI](https://github.com/Sahid-Nazar/Lab_1_PSI/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahid-Nazar/Lab_1_PSI/actions/workflows/ci.yml)

Del muestreo al filtrado: muestreo, DFT/FFT, convolución, filtros FIR y un caso aplicado (ECG: limpieza y detección de latidos).

## Integrantes

| Nombre | Rol |
|---|---|
| Sahid Nazar | |
| | |
| | |
| | |
| | |

## Instalación (sin Docker)

Requiere Python ≥ 3.11.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Pruebas

```bash
pytest -v
ruff check .
```

## Ejecución con Docker

```bash
docker compose build
docker compose run --rm tests   # pruebas unitarias y de integración
docker compose run --rm lab1    # regenera figuras, tablas e informe
```

## Estructura

```text
src/psi_lab/lab1/   código del laboratorio
tests/lab1/         pruebas unitarias e integración
informe/            informe (lab1.typ y lab1.pdf)
data/               datos descargados (no versionados)
resultados/         figuras y tablas generadas (no versionadas)
```
