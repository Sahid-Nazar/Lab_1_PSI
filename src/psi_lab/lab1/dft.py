"""DFT por definición, ventanas y espectro de amplitud."""

import numpy as np

from psi_lab.lab1._fft import fft

# máximo de elementos de la matriz de Fourier que se calculan a la vez
_ELEMENTOS_POR_BLOQUE = 2**20


def _dft_bloques(x, signo):
    """Suma x[n] exp(signo * 2j pi k n / N) para cada k, por bloques de filas."""
    n = len(x)
    cols = np.arange(n, dtype=np.int64)
    filas_por_bloque = max(1, _ELEMENTOS_POR_BLOQUE // n)
    res = np.empty(n, dtype=complex)
    for inicio in range(0, n, filas_por_bloque):
        k = np.arange(inicio, min(inicio + filas_por_bloque, n), dtype=np.int64)
        # k*n se reduce módulo N en enteros para no perder precisión
        fase = (k[:, None] * cols[None, :]) % n
        res[inicio : inicio + len(k)] = np.exp(signo * 2j * np.pi * fase / n) @ x
    return res


def dft(x):
    """DFT por definición, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N).

    x: arreglo 1D (real o complejo). Retorna X complejo, del mismo largo.
    """
    x = np.asarray(x, dtype=complex)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("x debe ser un arreglo 1D no vacío")
    return _dft_bloques(x, -1)


def idft(X):
    """DFT inversa por definición: x[n] = (1/N) sum_k X[k] exp(+2j pi k n / N)."""
    X = np.asarray(X, dtype=complex)
    if X.ndim != 1 or len(X) == 0:
        raise ValueError("X debe ser un arreglo 1D no vacío")
    return _dft_bloques(X, 1) / len(X)


def ventana(n, tipo):
    """Ventana de n puntos (simétrica). tipo: "rect"/"rectangular", "hann" o "hamming".

    El nombre no distingue mayúsculas. Retorna un arreglo de largo n.
    """
    nombre = str(tipo).lower()
    if nombre in ("rect", "rectangular"):
        return np.ones(n)
    if nombre not in ("hann", "hamming"):
        raise ValueError(f"ventana desconocida: {tipo!r}")
    # con un solo punto la ventana vale 1
    if n == 1:
        return np.ones(1)
    # fase de la ventana: 2 pi k / (n - 1)
    fase = 2 * np.pi * np.arange(n) / (n - 1)
    if nombre == "hann":
        return 0.5 - 0.5 * np.cos(fase)
    return 0.54 - 0.46 * np.cos(fase)


# referencia a la función, porque el parámetro de espectro tapa su nombre
_ventana = ventana


def espectro(x, fs, ventana="rect", nfft=None):
    """Espectro de amplitud de un lado.

    x: señal real. fs: frecuencia de muestreo [Hz]. ventana: "rect", "hann" o "hamming".
    nfft: largo de la FFT (por defecto len(x)); si es mayor se rellena con ceros y si es
    menor se usa x[:nfft]. Retorna (freqs [Hz], amp), de largo nfft//2 + 1, con la
    amplitud de un tono normalizada por la suma de la ventana.
    """
    x = np.asarray(x, dtype=float)
    if nfft is None:
        nfft = len(x)
    # se trunca si nfft es menor que el largo de la señal
    x = x[:nfft]
    # el nombre de la ventana se resuelve con la función del módulo
    w = _ventana(len(x), ventana)
    # relleno con ceros hasta nfft
    xw = np.zeros(nfft)
    xw[: len(x)] = x * w
    X = fft(xw)[: nfft // 2 + 1]
    amp = np.abs(X) / np.sum(w)
    # se duplica el lado positivo, salvo DC y Nyquist (si nfft es par)
    if nfft % 2 == 0:
        amp[1:-1] *= 2
    else:
        amp[1:] *= 2
    freqs = np.arange(nfft // 2 + 1) * fs / nfft
    return freqs, amp
