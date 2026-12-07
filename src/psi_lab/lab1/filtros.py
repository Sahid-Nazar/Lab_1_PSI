"""Filtros FIR por ventana, respuesta en frecuencia y filtrado con compensación de retardo."""

import numpy as np

from psi_lab.lab1._fft import fft
from psi_lab.lab1.convolucion import convolucion_fft
from psi_lab.lab1.dft import ventana as crear_ventana


def _validar_n_coef(n_coef):
    """Retorna n_coef como entero positivo."""
    if int(n_coef) != n_coef or n_coef < 1:
        raise ValueError("n_coef debe ser un entero positivo")
    return int(n_coef)


def _validar_frecuencia(f, fs, nombre="fc"):
    """La frecuencia de corte debe estar entre 0 y fs/2 (sin incluirlos)."""
    if not 0 < f < fs / 2:
        raise ValueError(f"{nombre} debe estar entre 0 y fs/2")


def _exigir_impar(n_coef, nombre):
    """Un FIR simétrico de largo par tiene un cero en fs/2: no sirve para este filtro."""
    if n_coef % 2 == 0:
        raise ValueError(f"{nombre} requiere n_coef impar (se recibió {n_coef})")


def _pasabajos(fc, fs, n_coef, ventana):
    """Sinc truncada, enventanada y normalizada para tener ganancia 1 en DC."""
    n_coef = _validar_n_coef(n_coef)
    _validar_frecuencia(fc, fs)
    # índices centrados en el retardo M = (n_coef - 1) / 2
    n = np.arange(n_coef) - (n_coef - 1) / 2
    # respuesta al impulso ideal por la ventana
    h = (2 * fc / fs) * np.sinc(2 * fc * n / fs) * crear_ventana(n_coef, ventana)
    # la suma de los coeficientes es la ganancia en DC
    return h / np.sum(h)


def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    """Pasabajos FIR por ventana.

    fc: frecuencia de corte [Hz], 0 < fc < fs/2. fs: frecuencia de muestreo [Hz].
    n_coef: número de coeficientes. ventana: "rect", "hann" o "hamming".
    Retorna h de largo n_coef con ganancia 1 en DC.
    """
    return _pasabajos(fc, fs, n_coef, ventana)


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    """Pasaaltos FIR por inversión espectral del pasabajos: delta[n - M] - h_lp[n].

    n_coef debe ser impar (si no, ValueError). Retorna h de largo n_coef.
    """
    n_coef = _validar_n_coef(n_coef)
    _exigir_impar(n_coef, "fir_pasaaltos")
    h = -_pasabajos(fc, fs, n_coef, ventana)
    # el impulso unitario va en el centro
    h[(n_coef - 1) // 2] += 1
    return h


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Pasabanda FIR: pasabajos de f2 menos pasabajos de f1 (0 < f1 < f2 < fs/2).

    Retorna h de largo n_coef.
    """
    if not f1 < f2:
        raise ValueError("f1 debe ser menor que f2")
    return _pasabajos(f2, fs, n_coef, ventana) - _pasabajos(f1, fs, n_coef, ventana)


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Rechazabanda FIR: pasabajos de f1 más pasaaltos de f2 (0 < f1 < f2 < fs/2).

    n_coef debe ser impar (si no, ValueError). Retorna h de largo n_coef.
    """
    if not f1 < f2:
        raise ValueError("f1 debe ser menor que f2")
    return _pasabajos(f1, fs, n_coef, ventana) + fir_pasaaltos(f2, fs, n_coef, ventana)


def respuesta_frecuencia(h, fs, n=4096):
    """Respuesta en frecuencia de h en n puntos entre 0 y fs/2 (sin incluir fs/2).

    h: coeficientes. fs: frecuencia de muestreo [Hz]. Retorna (freqs [Hz], H complejo),
    con la misma grilla que scipy.signal.freqz: freqs = k * fs / (2n), k = 0..n-1.
    """
    h = np.asarray(h, dtype=complex)
    # la FFT de largo 2n entrega la DTFT en k * fs / (2n); se usa la mitad inferior
    largo = 2 * n
    # si h es más largo que 2n se pliega: la DTFT en esos puntos no cambia
    bloques = -(-len(h) // largo)
    relleno = np.zeros(bloques * largo, dtype=complex)
    relleno[: len(h)] = h
    H = fft(relleno.reshape(bloques, largo).sum(axis=0))[:n]
    freqs = np.arange(n) * fs / largo
    return freqs, H


def filtrar(x, h):
    """Aplica h a x compensando el retardo (len(h) - 1) // 2.

    x: señal. h: coeficientes. Retorna un arreglo del mismo largo que x. Con len(h) par el
    retardo no es entero y se redondea hacia abajo.
    """
    x = np.asarray(x)
    # convolución lineal por FFT y recorte desde el retardo
    retardo = (len(h) - 1) // 2
    y = convolucion_fft(x, h)
    return y[retardo : retardo + len(x)]
