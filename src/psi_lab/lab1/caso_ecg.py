"""Caso ECG: contaminación, limpieza, detector de picos R (Pan-Tompkins simplificado) y métricas."""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
)

# ancho de transición de la ventana en unidades de fs / N
_FACTOR_TRANSICION = {"rect": 0.9, "rectangular": 0.9, "hann": 3.1, "hamming": 3.3}

METODOS_BASE = ("mediana", "promedio", "fir")


def _potencia(z):
    """Potencia media (valor cuadrático medio) de una señal."""
    return float(np.mean(np.asarray(z, dtype=float) ** 2))


def _impar(n):
    """Menor entero impar mayor o igual que n."""
    return int(n) | 1


def n_coef_requerido(df, fs, ventana="hamming"):
    """Número impar de coeficientes para un ancho de transición df [Hz] a fs [Hz].

    Usa df = k * fs / N con k = 0.9 (rect), 3.1 (hann) o 3.3 (hamming).
    """
    nombre = str(ventana).lower()
    if nombre not in _FACTOR_TRANSICION:
        raise ValueError(f"ventana desconocida: {ventana!r}")
    return _impar(math.ceil(_FACTOR_TRANSICION[nombre] * fs / df))


# ---------------------------------------------------------------- contaminación y SNR


def ruido_red(n, fs, f_red=50):
    """Interferencia de red: tono de f_red Hz más su tercer armónico con amplitud 1/3."""
    t = np.arange(n) / fs
    return np.cos(2 * np.pi * f_red * t) + np.cos(2 * np.pi * 3 * f_red * t) / 3


def _normalizar(c):
    """Quita la media y deja potencia unitaria."""
    c = np.asarray(c, dtype=float)
    c = c - np.mean(c)
    return c / np.sqrt(_potencia(c))


def _ajustar_largo(v, n):
    """Recorta o repite v hasta tener largo n."""
    v = np.asarray(v, dtype=float)
    return v[:n] if len(v) >= n else np.resize(v, n)


def contaminar(s, bw, ma, snr_db, fs):
    """Suma a s ruido de deriva (bw), muscular (ma) y de red, con el SNR pedido.

    s: ECG limpio [mV]. bw, ma: ruidos (se recortan o se repiten al largo de s).
    snr_db: SNR [dB] respecto a la potencia de s sin su media. fs: [Hz].
    Cada ruido se lleva a potencia unitaria y se suman con igual peso.
    Retorna (x = s + r, r).
    """
    s = np.asarray(s, dtype=float)
    n = len(s)
    potencia_senal = _potencia(s - np.mean(s))
    suma = (
        _normalizar(_ajustar_largo(bw, n))
        + _normalizar(_ajustar_largo(ma, n))
        + _normalizar(ruido_red(n, fs))
    )
    # el ruido total se escala para lograr el SNR pedido
    potencia_ruido = potencia_senal / 10 ** (snr_db / 10)
    r = suma * np.sqrt(potencia_ruido / _potencia(suma))
    return s + r, r


def snr_db(ref, y):
    """SNR [dB] de y respecto a la referencia: 10 log10(P(ref) / P(y - ref))."""
    ref = np.asarray(ref, dtype=float)
    error = _potencia(np.asarray(y, dtype=float) - ref)
    if error == 0:
        return math.inf
    return float(10 * np.log10(_potencia(ref) / error))


# ---------------------------------------------------------------- limpieza


def mediana_movil(x, ventana, bloque=32768):
    """Mediana móvil centrada de ventana impar, con bordes por reflexión.

    Se calcula por bloques de `bloque` muestras para no crear una copia enorme; el
    resultado es el mismo que de una sola vez.
    """
    x = np.asarray(x, dtype=float)
    if ventana % 2 == 0:
        raise ValueError("la ventana debe ser impar")
    mitad = ventana // 2
    ext = np.pad(x, mitad, mode="reflect")
    y = np.empty(len(x))
    for ini in range(0, len(x), bloque):
        fin = min(ini + bloque, len(x))
        # cada bloque incluye media ventana extra a cada lado
        tramo = ext[ini : fin + 2 * mitad]
        y[ini:fin] = np.median(sliding_window_view(tramo, ventana), axis=1)
    return y


def linea_base_mediana(x, fs):
    """Línea base con medianas en cascada de 200 ms y 600 ms (quita QRS y luego P/T)."""
    primera = mediana_movil(x, _impar(round(0.2 * fs)))
    return mediana_movil(primera, _impar(round(0.6 * fs)))


def linea_base_promedio(x, fs):
    """Línea base con un promedio móvil de 1 s (convolución por FFT)."""
    largo = _impar(round(fs))
    h = np.ones(largo) / largo
    ext = np.pad(np.asarray(x, dtype=float), largo, mode="reflect")
    return filtrar(ext, h)[largo : largo + len(x)]


def limpiar(x, fs, metodo_base="mediana"):
    """Quita deriva, red y ruido muscular de un ECG.

    x: ECG [mV]. fs: [Hz]. metodo_base: "mediana", "promedio" o "fir" (pasaaltos de 0.5 Hz).
    Cadena: línea base, rechazabanda 48-52 Hz y pasabajos de 40 Hz. La señal se extiende
    por reflexión antes de filtrar y se recorta al largo original. Retorna la señal limpia.
    """
    if metodo_base not in METODOS_BASE:
        raise ValueError(f"metodo_base debe ser uno de {METODOS_BASE}")
    x = np.asarray(x, dtype=float)
    # filtros: red (transición de 2 Hz) y pasabajos de 40 Hz (transición de 10 Hz)
    h_red = fir_rechazabanda(48, 52, fs, n_coef_requerido(2, fs))
    h_pb = fir_pasabajos(40, fs, n_coef_requerido(10, fs))
    h_pa = fir_pasaaltos(0.5, fs, n_coef_requerido(0.5, fs)) if metodo_base == "fir" else None
    # relleno por reflexión igual al filtro más largo
    pad = max(len(h_red), len(h_pb), 0 if h_pa is None else len(h_pa))
    ext = np.pad(x, pad, mode="reflect")
    if metodo_base == "mediana":
        y = ext - linea_base_mediana(ext, fs)
    elif metodo_base == "promedio":
        y = ext - linea_base_promedio(ext, fs)
    else:
        y = filtrar(ext, h_pa)
    y = filtrar(filtrar(y, h_red), h_pb)
    return y[pad : pad + len(x)]


# ---------------------------------------------------------------- detector de picos R


def _maximos_locales(y):
    """Índices i con y[i-1] < y[i] >= y[i+1]."""
    return np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1


def _umbral_adaptativo(integ, candidatos, fs):
    """Elige entre los máximos de la señal integrada los que corresponden a un QRS."""
    refractario = round(0.2 * fs)
    # inicialización con medianas del primer tramo (robusta a artefactos al inicio)
    n0 = min(int(8 * fs), len(integ))
    tramo = integ[:n0]
    paso = max(1, int(fs))
    spki = float(np.median([tramo[i : i + paso].max() for i in range(0, n0, paso)]))
    npki = float(np.median(tramo))
    umbral = npki + 0.25 * (spki - npki)

    # cada aceptado es [índice, valor, spki antes de aceptarlo]
    aceptados = []
    pendientes = []
    for p in candidatos:
        v = integ[p]
        # dentro del período refractario solo vale la cumbre más alta del lóbulo
        if aceptados and p - aceptados[-1][0] < refractario:
            if v > aceptados[-1][1]:
                aceptados[-1][0], aceptados[-1][1] = p, v
                spki = 0.125 * v + 0.875 * aceptados[-1][2]
                umbral = npki + 0.25 * (spki - npki)
            continue
        # búsqueda hacia atrás con umbral a la mitad si pasó demasiado tiempo sin latido
        if len(aceptados) >= 3:
            rr_prom = np.mean(np.diff([a[0] for a in aceptados[-9:]]))
            if p - aceptados[-1][0] > 1.66 * rr_prom:
                validos = [
                    (q, w) for q, w in pendientes
                    if w > 0.5 * umbral and q - aceptados[-1][0] >= refractario
                ]
                if validos:
                    q, w = max(validos, key=lambda par: par[1])
                    aceptados.append([q, w, spki])
                    spki = 0.25 * w + 0.75 * spki
                    pendientes = [par for par in pendientes if par[0] > q]
                    umbral = npki + 0.25 * (spki - npki)
        if v > umbral:
            aceptados.append([p, v, spki])
            spki = 0.125 * v + 0.875 * spki
            pendientes = []
        else:
            npki = 0.125 * v + 0.875 * npki
            pendientes.append((p, v))
        umbral = npki + 0.25 * (spki - npki)
    return np.array([a[0] for a in aceptados], dtype=int)


def pan_tompkins(x, fs):
    """Detecta picos R: pasabanda 5-15 Hz, derivada, cuadrado, promedio de 150 ms y umbral.

    x: ECG [mV]. fs: [Hz]. Retorna (r_muestras, etapas), con etapas un diccionario de
    señales del mismo largo que x: "pasabanda", "derivada", "cuadrado" e "integrada".
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    # pasabanda con transición de 4 Hz, derivada de 5 puntos y promedio de 150 ms
    h_pb = fir_pasabanda(5, 15, fs, n_coef_requerido(4, fs))
    h_der = np.array([1, 2, 0, -2, -1]) * fs / 8
    largo_int = round(0.15 * fs)
    h_int = np.ones(largo_int) / largo_int
    # extensión por reflexión para no perder latidos en los bordes
    pad = len(h_pb) + largo_int
    ext = np.pad(x, pad, mode="reflect")
    pasabanda = filtrar(ext, h_pb)
    derivada = filtrar(pasabanda, h_der)
    cuadrado = derivada**2
    integrada = filtrar(cuadrado, h_int)
    etapas = {
        "pasabanda": pasabanda[pad : pad + n],
        "derivada": derivada[pad : pad + n],
        "cuadrado": cuadrado[pad : pad + n],
        "integrada": integrada[pad : pad + n],
    }
    # candidatos: máximos locales de la señal integrada dentro de la señal original
    candidatos = _maximos_locales(integrada) - pad
    candidatos = candidatos[(candidatos >= 0) & (candidatos < n)]
    aceptados = _umbral_adaptativo(etapas["integrada"], candidatos, fs)
    if len(aceptados) == 0:
        return np.array([], dtype=int), etapas

    # ajuste al pico R: máximo de |pasabanda| en +-75 ms
    semiancho = round(0.075 * fs)
    refractario = round(0.2 * fs)
    absoluto = np.abs(etapas["pasabanda"])
    picos = []
    for p in aceptados:
        i0, i1 = max(0, p - semiancho), min(n, p + semiancho + 1)
        picos.append(i0 + int(np.argmax(absoluto[i0:i1])))
    # si dos ajustes quedan en el mismo lóbulo se conserva el mayor
    finales = []
    for q in sorted(set(picos)):
        if finales and q - finales[-1] < refractario:
            if absoluto[q] > absoluto[finales[-1]]:
                finales[-1] = q
        else:
            finales.append(q)
    return np.array(finales, dtype=int), etapas


# ---------------------------------------------------------------- evaluación y frecuencia


def evaluar(detectados, referencia, fs, tol=0.150):
    """Compara detecciones con anotaciones, emparejando 1 a 1 con tolerancia tol [s].

    detectados, referencia: índices de muestra. Retorna un diccionario con TP, FP, FN,
    Se = TP / (TP + FN) y VPP = TP / (TP + FP) (nan si el denominador es 0).
    """
    d = np.sort(np.asarray(detectados))
    r = np.sort(np.asarray(referencia))
    tol_muestras = tol * fs
    i = j = tp = 0
    # recorrido de ambos arreglos ordenados; cada elemento se usa una sola vez
    while i < len(r) and j < len(d):
        if d[j] < r[i] - tol_muestras:
            j += 1
        elif d[j] > r[i] + tol_muestras:
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    fp, fn = len(d) - tp, len(r) - tp
    se = tp / (tp + fn) if tp + fn else math.nan
    vpp = tp / (tp + fp) if tp + fp else math.nan
    return {"TP": tp, "FP": fp, "FN": fn, "Se": se, "VPP": vpp}


def frecuencia_cardiaca(r_muestras, fs):
    """Frecuencia cardíaca instantánea FC = 60 / RR.

    r_muestras: índices de los picos R. fs: [Hz]. Retorna (t [s] de cada latido desde el
    segundo, fc [lpm]).
    """
    r = np.asarray(r_muestras, dtype=float)
    if len(r) < 2:
        return np.array([]), np.array([])
    rr = np.diff(r) / fs
    return r[1:] / fs, 60 / rr


def error_fc_medio(detectados, referencia, fs):
    """Diferencia absoluta [lpm] entre la FC media de las detecciones y la de las anotaciones."""
    _, fc_det = frecuencia_cardiaca(detectados, fs)
    _, fc_ref = frecuencia_cardiaca(referencia, fs)
    return float(abs(np.mean(fc_det) - np.mean(fc_ref)))
