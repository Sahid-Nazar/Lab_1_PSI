"""Pruebas de la FFT propia contra np.fft como referencia."""

import numpy as np
import pytest

from psi_lab.lab1._fft import fft, ifft, siguiente_potencia_2

LARGOS = [1, 2, 3, 5, 8, 12, 100, 1000, 1024]


def senal_compleja(n, semilla=0):
    rng = np.random.default_rng(semilla)
    return rng.normal(size=n) + 1j * rng.normal(size=n)


@pytest.mark.parametrize("n", LARGOS)
def test_fft_coincide_con_numpy(n):
    x = senal_compleja(n)
    assert np.allclose(fft(x), np.fft.fft(x), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n", LARGOS)
def test_fft_de_senal_real(n):
    x = np.random.default_rng(1).normal(size=n)
    assert np.allclose(fft(x), np.fft.fft(x), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n", LARGOS)
def test_ifft_recupera_la_senal(n):
    x = senal_compleja(n, semilla=2)
    assert np.allclose(ifft(fft(x)), x, atol=1e-9)


@pytest.mark.parametrize("n", [1, 7, 64, 100])
def test_ifft_coincide_con_numpy(n):
    X = senal_compleja(n, semilla=3)
    assert np.allclose(ifft(X), np.fft.ifft(X), atol=1e-9)


def test_fft_acepta_listas():
    assert np.allclose(fft([1, 2, 3, 4]), np.fft.fft([1, 2, 3, 4]))


def test_fft_no_modifica_la_entrada():
    x = senal_compleja(12)
    copia = x.copy()
    fft(x)
    assert np.array_equal(x, copia)


def test_fft_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        fft([])
    with pytest.raises(ValueError):
        fft(np.ones((2, 2)))


@pytest.mark.parametrize(
    ("n", "esperado"),
    [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (1000, 1024), (1024, 1024), (1025, 2048)],
)
def test_siguiente_potencia_2(n, esperado):
    assert siguiente_potencia_2(n) == esperado
