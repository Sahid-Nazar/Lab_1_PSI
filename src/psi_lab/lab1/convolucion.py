"""Convolución lineal directa, por FFT y circular."""

import numpy as np

from psi_lab.lab1._fft import fft, ifft, siguiente_potencia_2


def _como_arreglo(x, nombre):
    """Convierte a arreglo 1D no vacío."""
    x = np.asarray(x)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError(f"{nombre} debe ser un arreglo 1D no vacío")
    return x


def _es_real(x, h):
    return not (np.iscomplexobj(x) or np.iscomplexobj(h))


def convolucion_directa(x, h):
    """Convolución lineal completa por definición, O(N·M).

    x, h: arreglos 1D. Retorna un arreglo de largo len(x) + len(h) - 1.
    """
    x = _como_arreglo(x, "x")
    h = _como_arreglo(h, "h")
    # se recorre el arreglo más corto (la convolución es conmutativa)
    corto, largo = (x, h) if len(x) <= len(h) else (h, x)
    y = np.zeros(len(x) + len(h) - 1, dtype=np.result_type(x.dtype, h.dtype, np.float64))
    # suma de copias de "largo" desplazadas y escaladas
    for i, c in enumerate(corto):
        y[i : i + len(largo)] += c * largo
    return y


def convolucion_fft(x, h):
    """Misma convolución lineal, vía el teorema de la convolución.

    x, h: arreglos 1D. Retorna un arreglo de largo len(x) + len(h) - 1
    (real si ambas entradas son reales).
    """
    x = _como_arreglo(x, "x")
    h = _como_arreglo(h, "h")
    largo_lineal = len(x) + len(h) - 1
    # relleno con ceros hasta una potencia de 2 sin solapamiento
    n = siguiente_potencia_2(largo_lineal)
    xp = np.zeros(n, dtype=complex)
    hp = np.zeros(n, dtype=complex)
    xp[: len(x)] = x
    hp[: len(h)] = h
    y = ifft(fft(xp) * fft(hp))[:largo_lineal]
    # con entradas reales la parte imaginaria es solo error numérico
    return y.real if _es_real(x, h) else y


def convolucion_circular(x, h, n=None):
    """Convolución circular de largo n, sin relleno adicional.

    x, h: arreglos 1D. n: largo de la salida (por defecto max(len(x), len(h)); no puede ser
    menor). Es la convolución lineal con las muestras de índice >= n plegadas módulo n.
    """
    x = _como_arreglo(x, "x")
    h = _como_arreglo(h, "h")
    if n is None:
        n = max(len(x), len(h))
    if n < max(len(x), len(h)):
        raise ValueError("n no puede ser menor que el largo de x ni de h")
    # las entradas más cortas que n se completan con ceros
    xp = np.zeros(n, dtype=complex)
    hp = np.zeros(n, dtype=complex)
    xp[: len(x)] = x
    hp[: len(h)] = h
    y = ifft(fft(xp) * fft(hp))
    return y.real if _es_real(x, h) else y
