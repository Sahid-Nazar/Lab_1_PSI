"""Pruebas de las funciones auxiliares de generar_resultados (sin depender de tiempos)."""

import math

import numpy as np
import pytest
from matplotlib.figure import Figure

from psi_lab.lab1.filtros import fir_pasabajos, respuesta_frecuencia
from psi_lab.lab1.generar_resultados import (
    _cruce,
    _en_db,
    _inicio_con_mas_errores,
    _medir,
    _pendiente,
    _tramo,
    copiar_figuras,
    medidas_transicion,
)


def test_pendiente_de_una_ley_de_potencias():
    n = 2 ** np.arange(4, 13)
    assert _pendiente(n, 3e-9 * n**2) == pytest.approx(2.0)
    assert _pendiente(n, 5e-7 * n) == pytest.approx(1.0)


def test_pendiente_usa_solo_el_regimen_asintotico():
    n = 2 ** np.arange(4, 13)
    # costo fijo grande al inicio: la pendiente global es baja, la asintótica es 2
    t = 1e-6 + 1e-9 * n**2
    assert _pendiente(n, t, n_min=2**9) > _pendiente(n, t, n_min=2**4)
    # desde N = 2^10 el costo fijo pesa menos del 0.1 %
    assert _pendiente(n, t, n_min=2**10) == pytest.approx(2.0, abs=0.02)


def test_pendiente_ignora_los_puntos_sin_medir():
    n = 2 ** np.arange(4, 13)
    t = (n**2).astype(float)
    t[-1] = math.nan
    assert _pendiente(n, t) == pytest.approx(2.0)


def test_cruce_de_dos_curvas():
    x = np.geomspace(1, 1000, 30)
    # y1 = x cruza a y2 = 10 en x = 10
    assert _cruce(x, x, np.full_like(x, 10.0)) == pytest.approx(10.0, rel=1e-6)


def test_cruce_sin_cruce_o_desde_el_inicio():
    x = np.array([1.0, 2.0, 4.0])
    assert math.isnan(_cruce(x, [1, 1, 1], [2, 2, 2]))
    assert _cruce(x, [3, 3, 3], [2, 2, 2]) == 1.0


def test_en_db():
    assert _en_db(1.0) == pytest.approx(0.0)
    assert _en_db(0.1) == pytest.approx(-20.0)
    # el cero no produce -inf
    assert np.isfinite(_en_db(0.0))


def test_medir_llama_a_la_funcion_y_retorna_un_tiempo_positivo():
    llamadas = []
    tiempo = _medir(lambda: llamadas.append(1), minimo=0.001, repeticiones=2)
    assert len(llamadas) >= 2
    assert tiempo > 0


def test_medidas_de_transicion_de_un_filtro_conocido():
    fs, fc = 1000.0, 100.0
    freqs, H = respuesta_frecuencia(fir_pasabajos(fc, fs, 201, "hamming"), fs)
    f1, f_nulo, ancho, atenuacion = medidas_transicion(freqs, _en_db(H), fc)
    # la banda de transición rodea a fc y la atenuación es la de Hamming (~53 dB)
    assert f1 < fc < f_nulo
    assert ancho == pytest.approx(f_nulo - f1)
    assert atenuacion == pytest.approx(53, abs=3)


def test_medidas_de_transicion_sin_nulo():
    freqs = np.linspace(0, 500, 100)
    # una respuesta que nunca baja de -15 dB no tiene primer nulo
    resultado = medidas_transicion(freqs, np.full(100, -5.0), 100)
    assert all(math.isnan(v) for v in resultado)


def test_tramo_se_ajusta_al_largo_de_la_senal():
    assert _tramo(10_000, 100, 10, 20) == slice(1000, 3000)
    # un inicio muy tardío se corre hacia atrás
    assert _tramo(1000, 100, 50, 5) == slice(500, 1000)
    # una duración mayor que la señal toma todo
    assert _tramo(300, 100, 0, 20) == slice(0, 300)


def test_inicio_con_mas_errores():
    fs = 100
    errores = np.array([100, 5000, 5100, 5200, 9000])
    ini = _inicio_con_mas_errores(errores, 10_000, fs, 10)
    # la ventana de 10 s elegida contiene el grupo de tres errores
    assert ini <= 5000 and ini + 10 * fs >= 5200
    assert _inicio_con_mas_errores(np.array([]), 10_000, fs, 10) == 0


def test_figuras_sin_pyplot_se_guardan(tmp_path):
    fig = Figure(figsize=(2, 2))
    fig.subplots().plot([0, 1], [0, 1])
    fig.savefig(tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 0


def test_copiar_figuras_solo_copia_png_y_reemplaza(tmp_path):
    origen = tmp_path / "resultados" / "figuras"
    origen.mkdir(parents=True)
    (origen / "a.png").write_bytes(b"nueva")
    (origen / "notas.txt").write_text("no es figura", encoding="utf-8")
    destino = tmp_path / "informe" / "figuras"
    destino.mkdir(parents=True)
    # una versión anterior de la figura se reemplaza
    (destino / "a.png").write_bytes(b"vieja")
    assert copiar_figuras(origen, destino) == [destino / "a.png"]
    assert (destino / "a.png").read_bytes() == b"nueva"
    assert not (destino / "notas.txt").exists()


def test_copiar_figuras_crea_la_carpeta(tmp_path):
    origen = tmp_path / "figuras"
    origen.mkdir()
    (origen / "b.png").write_bytes(b"png")
    destino = tmp_path / "informe" / "figuras"
    copiar_figuras(origen, destino)
    assert (destino / "b.png").is_file()
