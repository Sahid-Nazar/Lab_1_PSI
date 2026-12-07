"""Pruebas de dft, idft, ventanas y espectro (propiedades teóricas)."""

import numpy as np
import pytest

from psi_lab.lab1._fft import fft
from psi_lab.lab1.dft import dft, espectro, idft, ventana

LARGOS = [1, 2, 7, 64, 100, 257]


def senal_real(n, semilla=0):
    return np.random.default_rng(semilla).normal(size=n)


@pytest.mark.parametrize("n", LARGOS)
def test_dft_coincide_con_numpy(n):
    x = senal_real(n)
    assert np.allclose(dft(x), np.fft.fft(x), rtol=1e-9, atol=1e-9)


def test_dft_de_senal_compleja():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50) + 1j * rng.normal(size=50)
    assert np.allclose(dft(x), np.fft.fft(x), rtol=1e-9, atol=1e-9)


def test_dft_con_varios_bloques_de_filas():
    # con n = 2100 la matriz se calcula en varios bloques
    x = senal_real(2100, semilla=2)
    assert np.allclose(dft(x), np.fft.fft(x), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n", LARGOS)
def test_idft_recupera_la_senal(n):
    x = senal_real(n, semilla=3)
    assert np.allclose(idft(dft(x)), x, atol=1e-9)


@pytest.mark.parametrize("n", [8, 15, 100])
def test_simetria_conjugada_de_senal_real(n):
    X = dft(senal_real(n, semilla=4))
    # X[N-k] = conj(X[k]) para k = 1..N-1
    assert np.allclose(X[1:][::-1], np.conj(X[1:]), atol=1e-9)
    # la componente de continua es real
    assert abs(X[0].imag) < 1e-9


@pytest.mark.parametrize("n", [16, 99, 250])
def test_parseval(n):
    x = senal_real(n, semilla=5)
    X = dft(x)
    assert np.sum(np.abs(x) ** 2) == pytest.approx(np.sum(np.abs(X) ** 2) / n, rel=1e-9)


def test_dft_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        dft([])
    with pytest.raises(ValueError):
        idft(np.ones((2, 2)))


@pytest.mark.parametrize("tipo", ["rect", "hann", "hamming"])
def test_espectro_de_tono_en_bin_exacto(tipo):
    fs, n, f, amplitud = 1000.0, 1000, 100.0, 2.5
    t = np.arange(n) / fs
    freqs, amp = espectro(amplitud * np.cos(2 * np.pi * f * t), fs, ventana=tipo)
    # el pico cae en f y su valor es la amplitud del tono
    assert freqs[np.argmax(amp)] == pytest.approx(f)
    assert amp.max() == pytest.approx(amplitud, rel=1e-2)


def test_espectro_amplitud_de_continua_y_nyquist():
    # una constante de valor 3 tiene amplitud 3 en DC
    _, amp = espectro(np.full(64, 3.0), fs=10)
    assert amp[0] == pytest.approx(3.0)
    # un tono en Nyquist alterna +1, -1 y tiene amplitud 1
    _, amp = espectro((-1.0) ** np.arange(64), fs=10)
    assert amp[-1] == pytest.approx(1.0)


def test_espectro_con_relleno_de_ceros():
    fs, n, nfft = 1000.0, 100, 800
    freqs, amp = espectro(senal_real(n), fs, nfft=nfft)
    assert len(freqs) == len(amp) == nfft // 2 + 1
    assert np.allclose(np.diff(freqs), fs / nfft)


def test_espectro_con_nfft_menor_usa_el_inicio_de_la_senal():
    x = senal_real(200, semilla=6)
    f1, a1 = espectro(x, 500.0, ventana="hann", nfft=64)
    f2, a2 = espectro(x[:64], 500.0, ventana="hann")
    assert np.allclose(f1, f2)
    assert np.allclose(a1, a2)


def test_espectro_con_nfft_impar():
    freqs, amp = espectro(senal_real(33), fs=100.0)
    assert len(freqs) == len(amp) == 17


def test_espectro_coincide_con_numpy_en_modulo():
    x = senal_real(128, semilla=7)
    _, amp = espectro(x, 100.0)
    ref = np.abs(np.fft.rfft(x)) / len(x)
    ref[1:-1] *= 2
    assert np.allclose(amp, ref)


@pytest.mark.parametrize("nombre", ["Rect", "rectangular", "RECT", "HANN", "Hamming"])
def test_ventana_acepta_nombres_sin_distinguir_mayusculas(nombre):
    assert len(ventana(16, nombre)) == 16


def test_ventana_nombre_desconocido():
    with pytest.raises(ValueError):
        ventana(16, "blackman")


def test_formas_de_las_ventanas():
    n = 51
    assert np.all(ventana(n, "rect") == 1)
    hann, hamming = ventana(n, "hann"), ventana(n, "hamming")
    # extremos: Hann vale 0 y Hamming 0.08; el centro vale 1 en ambas
    assert hann[0] == pytest.approx(0, abs=1e-12)
    assert hamming[0] == pytest.approx(0.08)
    assert hann[n // 2] == pytest.approx(1)
    assert hamming[n // 2] == pytest.approx(1)
    # simetría
    assert np.allclose(hann, hann[::-1])
    assert np.allclose(hamming, hamming[::-1])
    # un solo punto
    assert ventana(1, "hann") == pytest.approx([1.0])


def test_fft_de_largo_grande_no_potencia_de_2():
    x = senal_real(100_003, semilla=8)
    esperado = np.fft.fft(x)
    assert np.allclose(fft(x), esperado, rtol=1e-9, atol=1e-9 * np.max(np.abs(esperado)))
