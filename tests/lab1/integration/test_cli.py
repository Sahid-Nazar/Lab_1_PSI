"""Flujo del comando psi-lab1 sin descargar datos."""

from psi_lab.lab1.generar_resultados import main


def test_cli_crea_carpetas_de_salida(tmp_path):
    salida = tmp_path / "resultados"
    codigo = main(["--sintetico", "--sin-informe", "--salida", str(salida)])
    assert codigo == 0
    assert (salida / "figuras").is_dir()
    assert (salida / "tablas").is_dir()
