"""Pruebas de muestreo y frecuencia aparente."""

import math

import numpy as np
import pytest

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_largo_y_espaciado():
    fs, duracion = 200.0, 1.5
    t, x = muestrear(lambda t: np.sin(2 * np.pi * 5 * t), fs, duracion)
    # largo fs * duracion y mismo largo en t y x
    assert len(t) == len(x) == 300
    # espaciado uniforme de 1 / fs, empezando en 0
    assert t[0] == 0.0
    assert np.allclose(np.diff(t), 1 / fs)


def test_redondeo_evita_perder_una_muestra():
    # 0.3 * 10 = 2.9999999999999996 en punto flotante
    t, x = muestrear(lambda t: t, fs=10, duracion=0.3)
    assert len(t) == len(x) == 3


def test_evalua_la_funcion_en_los_instantes():
    t, x = muestrear(lambda t: 3 * t + 1, fs=50, duracion=1)
    assert np.allclose(x, 3 * t + 1)


def test_acepta_funciones_escalares():
    # math.cos no acepta arreglos y una función con if tampoco
    t, x = muestrear(lambda t: math.cos(2 * math.pi * 3 * t), fs=40, duracion=1)
    assert np.allclose(x, np.cos(2 * np.pi * 3 * t))
    t, x = muestrear(lambda t: 1.0 if t < 0.5 else -1.0, fs=10, duracion=1)
    assert np.array_equal(x, np.where(t < 0.5, 1.0, -1.0))


def test_funcion_constante_da_una_muestra_por_instante():
    # una función que no depende de t igual entrega N muestras
    t, x = muestrear(lambda t: 2.0, fs=20, duracion=1)
    assert len(x) == len(t) == 20
    assert np.all(x == 2.0)


@pytest.mark.parametrize("f", [3, 7, 13, 23])
def test_alias_de_la_tarea_1(f):
    # con fs = 10 Hz las cuatro senoidales se ven como 3 Hz
    assert frecuencia_alias(f, 10) == pytest.approx(3.0)


def test_alias_en_los_bordes():
    fs = 10.0
    assert frecuencia_alias(0, fs) == 0.0
    assert frecuencia_alias(fs / 2, fs) == fs / 2
    assert frecuencia_alias(fs, fs) == 0.0
    # una frecuencia negativa se comporta como su valor absoluto
    for f in [1.0, 3.0, 5.0, 7.0, 13.0, 23.0]:
        assert frecuencia_alias(-f, fs) == frecuencia_alias(f, fs)


def test_alias_escalar_retorna_float():
    assert isinstance(frecuencia_alias(13, 10), float)


def test_alias_acepta_arreglos():
    res = frecuencia_alias(np.array([3, 7, 13, 23]), 10)
    assert isinstance(res, np.ndarray)
    assert np.allclose(res, 3.0)


def test_alias_siempre_en_rango():
    rng = np.random.default_rng(0)
    fs = rng.uniform(1, 2000, size=500)
    f = rng.uniform(-5000, 5000, size=500)
    res = frecuencia_alias(f, fs)
    assert np.all(res >= 0)
    assert np.all(res <= fs / 2)


def test_alias_invariante_a_multiplos_de_fs():
    # f y f + k * fs producen la misma frecuencia aparente
    rng = np.random.default_rng(1)
    fs = 100.0
    f = rng.uniform(0, 500, size=100)
    for k in (-3, 1, 4):
        assert np.allclose(frecuencia_alias(f + k * fs, fs), frecuencia_alias(f, fs))


def test_cosenos_de_3_y_13_hz_dan_las_mismas_muestras():
    fs, duracion = 10, 2
    _, x3 = muestrear(lambda t: np.cos(2 * np.pi * 3 * t), fs, duracion)
    _, x13 = muestrear(lambda t: np.cos(2 * np.pi * 13 * t), fs, duracion)
    assert np.allclose(x3, x13)


def test_pico_del_espectro_cae_en_la_frecuencia_alias():
    rng = np.random.default_rng(2)
    n = 512
    probados = 0
    while probados < 50:
        fs = rng.uniform(100, 1000)
        f = rng.uniform(0, 3 * fs)
        alias = frecuencia_alias(f, fs)
        resolucion = fs / n
        # se descartan alias pegados a 0 o a fs/2, donde el pico se corre al borde
        if alias < 2 * resolucion or fs / 2 - alias < 2 * resolucion:
            continue
        _, x = muestrear(lambda t, f=f: np.cos(2 * np.pi * f * t), fs, n / fs)
        freqs, amp = espectro(x, fs)
        # el pico queda a menos de una resolución del alias
        assert abs(freqs[np.argmax(amp)] - alias) < resolucion
        probados += 1
