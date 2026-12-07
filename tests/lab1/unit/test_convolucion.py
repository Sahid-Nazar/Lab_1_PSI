"""Pruebas de convolución directa, por FFT y circular."""

import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_circular, convolucion_directa, convolucion_fft

# pares (largo de x, largo de h); incluye largo 1 y largos no potencia de 2
LARGOS = [(1, 1), (1, 7), (9, 1), (5, 5), (16, 3), (100, 31), (37, 128), (300, 301)]
IMPLEMENTACIONES = [convolucion_directa, convolucion_fft]


def par(nx, nh, semilla=0):
    rng = np.random.default_rng(semilla)
    return rng.normal(size=nx), rng.normal(size=nh)


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
@pytest.mark.parametrize(("nx", "nh"), LARGOS)
def test_coincide_con_numpy(conv, nx, nh):
    x, h = par(nx, nh)
    assert np.allclose(conv(x, h), np.convolve(x, h, mode="full"), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
def test_senales_complejas(conv):
    rng = np.random.default_rng(1)
    x = rng.normal(size=20) + 1j * rng.normal(size=20)
    h = rng.normal(size=7) + 1j * rng.normal(size=7)
    assert np.allclose(conv(x, h), np.convolve(x, h), atol=1e-9)


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
def test_acepta_listas_y_enteros(conv):
    assert np.allclose(conv([1, 2, 3], [0, 1, 0.5]), np.convolve([1, 2, 3], [0, 1, 0.5]))


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
@pytest.mark.parametrize("n0", [0, 1, 5, 13])
def test_impulso_desplazado_desplaza_la_senal(conv, n0):
    x = par(40, 1)[0]
    delta = np.zeros(n0 + 1)
    delta[n0] = 1
    y = conv(x, delta)
    # las n0 primeras muestras son cero y luego aparece x
    assert np.allclose(y[:n0], 0, atol=1e-9)
    assert np.allclose(y[n0 : n0 + len(x)], x, atol=1e-9)


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
def test_conmutatividad(conv):
    x, h = par(23, 60, semilla=2)
    assert np.allclose(conv(x, h), conv(h, x), atol=1e-9)


@pytest.mark.parametrize("conv", IMPLEMENTACIONES)
@pytest.mark.parametrize(("nx", "nh"), LARGOS)
def test_largo_de_salida(conv, nx, nh):
    x, h = par(nx, nh)
    assert len(conv(x, h)) == nx + nh - 1


def test_salida_de_fft_es_real_con_entradas_reales():
    x, h = par(30, 10)
    assert not np.iscomplexobj(convolucion_fft(x, h))


def plegar(y, n):
    """Pliega y módulo n: suma las muestras con el mismo índice mod n."""
    res = np.zeros(n)
    for k, v in enumerate(y):
        res[k % n] += v
    return res


@pytest.mark.parametrize(("nx", "nh"), [(8, 3), (10, 10), (31, 12), (5, 40)])
def test_circular_es_la_lineal_plegada(nx, nh):
    x, h = par(nx, nh, semilla=3)
    n = max(nx, nh)
    esperado = plegar(np.convolve(x, h), n)
    assert np.allclose(convolucion_circular(x, h), esperado, atol=1e-9)


def test_circular_con_n_explicito():
    x, h = par(12, 5, semilla=4)
    for n in (12, 15, 20):
        assert np.allclose(
            convolucion_circular(x, h, n), plegar(np.convolve(x, h), n), atol=1e-9
        )


def test_circular_sin_solapamiento_es_la_lineal():
    # con n >= len(x) + len(h) - 1 no hay nada que plegar
    x, h = par(12, 5, semilla=5)
    y = convolucion_circular(x, h, n=len(x) + len(h) - 1)
    assert np.allclose(y, np.convolve(x, h), atol=1e-9)


def test_circular_difiere_de_la_lineal_en_las_primeras_muestras():
    # el solapamiento afecta justo las muestras iniciales
    x, h = par(20, 6, semilla=6)
    lineal = np.convolve(x, h)
    circular = convolucion_circular(x, h)
    assert not np.allclose(circular[: len(h) - 1], lineal[: len(h) - 1])
    # fuera de la zona de solapamiento coinciden
    assert np.allclose(circular[len(h) - 1 :], lineal[len(h) - 1 : len(x)], atol=1e-9)


@pytest.mark.parametrize("funcion", [convolucion_directa, convolucion_fft, convolucion_circular])
def test_rechaza_entradas_vacias(funcion):
    with pytest.raises(ValueError):
        funcion([], [1.0])
    with pytest.raises(ValueError):
        funcion([1.0], np.ones((2, 2)))


def test_circular_rechaza_n_menor():
    with pytest.raises(ValueError):
        convolucion_circular(np.ones(8), np.ones(3), n=5)
