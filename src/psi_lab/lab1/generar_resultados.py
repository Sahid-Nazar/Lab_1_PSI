"""Genera las figuras, tablas e informe del Laboratorio 1 (comando psi-lab1)."""

import argparse
from pathlib import Path


def main(argv=None):
    """Punto de entrada del servicio lab1. Retorna 0 si termina bien."""
    parser = argparse.ArgumentParser(
        prog="psi-lab1",
        description="Regenera las figuras, tablas e informe del Laboratorio 1.",
    )
    parser.add_argument("--sintetico", action="store_true", help="usa solo senales sinteticas")
    parser.add_argument("--sin-informe", action="store_true", help="no compila el informe")
    parser.add_argument("--salida", default="resultados", help="carpeta de resultados")
    args = parser.parse_args(argv)

    # carpetas de salida
    salida = Path(args.salida)
    (salida / "figuras").mkdir(parents=True, exist_ok=True)
    (salida / "tablas").mkdir(parents=True, exist_ok=True)

    print("Resultados en", salida.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
