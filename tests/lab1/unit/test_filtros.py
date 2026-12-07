"""Pruebas de los filtros FIR (propiedades teóricas y comparación con scipy.signal.freqz)."""

import numpy as np
import pytest
from scipy.signal import freqz

from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)

FS = 1000.0
N_COEF = 201

# cada filtro con su banda de paso y de rechazo [Hz]; los márgenes dejan fuera la transición
# (Hamming con 201 coeficientes: ancho de transición ~ 3.3 * fs / N = 16 Hz)
FILTROS = {
    "pasabajos": (
        lambda: fir_pasabajos(100, FS, N_COEF),
        [(0, 70)],
        [(130, 500)],
    ),
    "pasaaltos": (
        lambda: fir_pasaaltos(300, FS, N_COEF),
        [(350, 500)],
        [(0, 250)],
    ),
    "pasabanda": (
        lambda: fir_pasabanda(100, 200, FS, N_COEF),
        [(130, 170)],
        [(0, 60), (240, 500)],
    ),
    "rechazabanda": (
        lambda: fir_rechazabanda(100, 200, FS, N_COEF),
        [(0, 60), (240, 500)],
        [(130, 170)],
    ),
}


def ganancias(h, bandas):
    """Valores de |H| dentro de las bandas dadas."""
    freqs, H = respuesta_frecuencia(h, FS)
    mascara = np.zeros(len(freqs), dtype=bool)
    for f_ini, f_fin in bandas:
        mascara |= (freqs >= f_ini) & (freqs <= f_fin)
    return np.abs(H[mascara])


@pytest.mark.parametrize("nombre", list(FILTROS))
def test_ganancia_en_banda_de_paso(nombre):
    diseno, paso, _ = FILTROS[nombre]
    g = ganancias(diseno(), paso)
    assert np.all(np.abs(g - 1) < 0.02)


@pytest.mark.parametrize("nombre", list(FILTROS))
def test_atenuacion_en_banda_de_rechazo(nombre):
    diseno, _, rechazo = FILTROS[nombre]
    g_db = 20 * np.log10(ganancias(diseno(), rechazo))
    assert np.all(g_db < -40)


@pytest.mark.parametrize("nombre", list(FILTROS))
def test_coeficientes_simetricos(nombre):
    h = FILTROS[nombre][0]()
    assert len(h) == N_COEF
    assert np.allclose(h, h[::-1], atol=1e-12)


def test_simetria_con_largo_par():
    # en pasabajos y pasabanda el largo par también es simétrico
    for h in (fir_pasabajos(100, FS, 100), fir_pasabanda(100, 200, FS, 100)):
        assert np.allclose(h, h[::-1], atol=1e-12)


def test_suma_de_coeficientes():
    # la suma es la ganancia en DC
    assert np.sum(fir_pasabajos(100, FS, N_COEF)) == pytest.approx(1.0)
    assert np.sum(fir_pasaaltos(300, FS, N_COEF)) == pytest.approx(0.0, abs=1e-12)
    assert np.sum(fir_pasabanda(100, 200, FS, N_COEF)) == pytest.approx(0.0, abs=1e-12)
    assert np.sum(fir_rechazabanda(100, 200, FS, N_COEF)) == pytest.approx(1.0)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming", "Rectangular", "HANN"])
def test_pasabajos_con_cada_ventana(ventana):
    h = fir_pasabajos(100, FS, 101, ventana)
    assert len(h) == 101
    assert np.sum(h) == pytest.approx(1.0)


def test_ventana_desconocida():
    with pytest.raises(ValueError):
        fir_pasabajos(100, FS, 51, "blackman")


def test_inversion_espectral_suma_uno_con_el_pasabajos():
    # pasabajos + pasaaltos con el mismo corte = impulso en el centro
    suma = fir_pasabajos(150, FS, 101) + fir_pasaaltos(150, FS, 101)
    esperado = np.zeros(101)
    esperado[50] = 1
    assert np.allclose(suma, esperado, atol=1e-12)


def test_ancho_de_transicion_disminuye_con_mas_coeficientes():
    # con más coeficientes la banda de transición es más angosta
    def f_menos_40_db(n_coef):
        freqs, H = respuesta_frecuencia(fir_pasabajos(100, FS, n_coef), FS)
        return freqs[np.argmax(20 * np.log10(np.abs(H) + 1e-300) < -40)]

    assert f_menos_40_db(201) < f_menos_40_db(101) < f_menos_40_db(51)


@pytest.mark.parametrize("n", [64, 512, 4096])
def test_respuesta_frecuencia_coincide_con_freqz(n):
    h = fir_pasabajos(100, FS, 101)
    freqs, H = respuesta_frecuencia(h, FS, n=n)
    freqs_ref, H_ref = freqz(h, worN=n, fs=FS)
    assert np.allclose(freqs, freqs_ref)
    assert np.allclose(H, H_ref, atol=1e-9)


def test_respuesta_frecuencia_pliega_h_mas_largo_que_2n():
    # len(h) = 301 > 2n = 128
    h = np.random.default_rng(0).normal(size=301)
    freqs, H = respuesta_frecuencia(h, FS, n=64)
    freqs_ref, H_ref = freqz(h, worN=64, fs=FS)
    assert np.allclose(freqs, freqs_ref)
    assert np.allclose(H, H_ref, atol=1e-9)


def test_respuesta_frecuencia_con_n_no_potencia_de_2():
    h = fir_pasabajos(100, FS, 51)
    _, H = respuesta_frecuencia(h, FS, n=300)
    _, H_ref = freqz(h, worN=300, fs=FS)
    assert np.allclose(H, H_ref, atol=1e-9)


def test_filtrar_conserva_el_largo():
    x = np.random.default_rng(1).normal(size=500)
    for h in (fir_pasabajos(100, FS, 101), fir_pasabajos(100, FS, 100), np.array([1.0])):
        assert len(filtrar(x, h)) == len(x)


def test_filtrar_no_desplaza_un_pulso():
    # pulso gaussiano centrado en la muestra 150
    n = np.arange(400)
    x = np.exp(-0.5 * ((n - 150) / 6) ** 2)
    y = filtrar(x, fir_pasabajos(100, FS, 101))
    assert np.argmax(y) == np.argmax(x) == 150


def test_filtrar_conserva_una_senoidal_en_la_banda_de_paso():
    # 20 Hz pasa por un pasabajos de 100 Hz sin cambio de amplitud ni de fase
    t = np.arange(1000) / FS
    x = np.cos(2 * np.pi * 20 * t)
    h = fir_pasabajos(100, FS, 101)
    y = filtrar(x, h)
    medio = slice(len(h), len(x) - len(h))
    assert np.allclose(y[medio], x[medio], atol=0.02)


def test_filtrar_elimina_una_senoidal_en_la_banda_de_rechazo():
    t = np.arange(1000) / FS
    h = fir_pasabajos(100, FS, 101)
    y = filtrar(np.cos(2 * np.pi * 300 * t), h)
    medio = slice(len(h), 1000 - len(h))
    assert np.max(np.abs(y[medio])) < 0.01


@pytest.mark.parametrize("n_coef", [100, 50])
def test_largo_par_en_pasaaltos_y_rechazabanda(n_coef):
    with pytest.raises(ValueError):
        fir_pasaaltos(300, FS, n_coef)
    with pytest.raises(ValueError):
        fir_rechazabanda(100, 200, FS, n_coef)


@pytest.mark.parametrize("n_coef", [100, 101, 50])
def test_largo_en_pasabajos_y_pasabanda(n_coef):
    assert len(fir_pasabajos(100, FS, n_coef)) == n_coef
    assert len(fir_pasabanda(100, 200, FS, n_coef)) == n_coef


@pytest.mark.parametrize("fc", [0, -10, 500, 700])
def test_frecuencia_de_corte_fuera_de_rango(fc):
    with pytest.raises(ValueError):
        fir_pasabajos(fc, FS, 51)


def test_bandas_mal_ordenadas():
    with pytest.raises(ValueError):
        fir_pasabanda(200, 100, FS, 51)
    with pytest.raises(ValueError):
        fir_rechazabanda(200, 100, FS, 51)


@pytest.mark.parametrize("n_coef", [0, -3, 10.5])
def test_n_coef_invalido(n_coef):
    with pytest.raises(ValueError):
        fir_pasabajos(100, FS, n_coef)
