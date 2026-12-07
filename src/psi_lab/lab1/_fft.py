"""FFT propia (radix-2 iterativa y Bluestein). Módulo privado, solo NumPy."""

import numpy as np


def siguiente_potencia_2(n):
    """Menor potencia de 2 mayor o igual que n (n entero positivo)."""
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _es_potencia_2(n):
    return n > 0 and (n & (n - 1)) == 0


def _fft_radix2(x):
    """FFT radix-2 iterativa y vectorizada. El largo de x debe ser potencia de 2."""
    n = len(x)
    if n == 1:
        return x.copy()
    bits = n.bit_length() - 1
    # permutación por inversión de bits
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    a = x[rev]
    # etapas de mariposa: bloques de largo 2, 4, ..., n
    m = 2
    while m <= n:
        mitad = m // 2
        # factores de giro de la etapa
        w = np.exp(-2j * np.pi * np.arange(mitad) / m)
        a = a.reshape(-1, m)
        par = a[:, :mitad]
        impar = a[:, mitad:] * w
        a = np.concatenate((par + impar, par - impar), axis=1)
        m *= 2
    return a.reshape(n)


def _fft_bluestein(x):
    """FFT de largo arbitrario: la DFT se escribe como una convolución con un chirp."""
    n = len(x)
    # chirp exp(-j pi k^2 / n); k^2 se reduce módulo 2n en enteros para no perder precisión
    k = np.arange(n, dtype=np.int64)
    chirp = np.exp(-1j * np.pi * ((k * k) % (2 * n)) / n)
    # largo de la convolución circular, sin solapamiento
    m = siguiente_potencia_2(2 * n - 1)
    a = np.zeros(m, dtype=complex)
    a[:n] = x * chirp
    # núcleo con el chirp conjugado, extendido de forma simétrica
    b = np.zeros(m, dtype=complex)
    b[:n] = np.conj(chirp)
    b[m - n + 1 :] = np.conj(chirp[1:][::-1])
    # convolución circular por el teorema de la convolución
    conv = _ifft_radix2(_fft_radix2(a) * _fft_radix2(b))
    return chirp * conv[:n]


def _ifft_radix2(X):
    return np.conj(_fft_radix2(np.conj(X))) / len(X)


def fft(x):
    """FFT de una señal 1D (arreglo o lista) de cualquier largo. Retorna un arreglo complejo."""
    x = np.asarray(x, dtype=complex)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("x debe ser un arreglo 1D no vacío")
    n = len(x)
    # largo 1: la DFT es la propia señal
    if n == 1:
        return x.copy()
    if _es_potencia_2(n):
        return _fft_radix2(x)
    return _fft_bluestein(x)


def ifft(X):
    """FFT inversa: conj(fft(conj(X))) / N. Retorna un arreglo complejo."""
    X = np.asarray(X, dtype=complex)
    return np.conj(fft(np.conj(X))) / len(X)
