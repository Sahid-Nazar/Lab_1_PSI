"""Muestreo de señales y frecuencia aparente (aliasing)."""

import numpy as np


def muestrear(fun, fs, duracion):
    """Evalúa fun(t) en t = n / fs, n = 0..N-1.

    fun: función que recibe un arreglo de tiempos [s]. fs: frecuencia de
    muestreo [Hz]. duracion: duración [s]. Retorna (t [s], x).
    """
    # número de muestras, redondeado para no perder una por error de punto flotante
    n = round(fs * duracion)
    # instantes de muestreo
    t = np.arange(n) / fs
    # señal evaluada en esos instantes
    x = np.asarray(fun(t), dtype=float)
    return t, x


def frecuencia_alias(f, fs):
    """Frecuencia aparente en [0, fs/2] de una senoidal de f Hz muestreada a fs Hz."""
    # resto de la frecuencia dentro de un periodo de muestreo
    r = np.mod(np.abs(f), fs)
    # se refleja la mitad superior hacia [0, fs/2]
    res = np.where(r > fs / 2, fs - r, r)
    # con entrada escalar se retorna un float
    return float(res) if np.ndim(f) == 0 else res
