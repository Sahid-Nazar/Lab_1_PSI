"""Genera las figuras, tablas e informe del Laboratorio 1 (comando psi-lab1)."""

import argparse
import csv
import math
import time
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1._fft import fft as fft_propia
from psi_lab.lab1.caso_ecg import (
    METODOS_BASE,
    contaminar,
    emparejar,
    error_fc_medio,
    escalar_a_snr,
    evaluar,
    frecuencia_cardiaca,
    limpiar,
    n_coef_requerido,
    pan_tompkins,
    quitar_linea_base,
    ruido_red,
    ruido_unitario,
    snr_db,
)
from psi_lab.lab1.convolucion import convolucion_circular, convolucion_directa, convolucion_fft
from psi_lab.lab1.datos import (
    descargar_datos,
    ecg_sintetico,
    leer_registro,
    leer_ruido,
    ruidos_sinteticos,
)
from psi_lab.lab1.dft import dft, espectro
from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasabajos,
    fir_rechazabanda,
    respuesta_frecuencia,
)
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

# paleta de colores distinguibles (Okabe-Ito)
AZUL, NARANJA, VERDE = "#0072B2", "#E69F00", "#009E73"
ROJO, MORADO, CELESTE = "#D55E00", "#CC79A7", "#56B4E9"
GRIS, NEGRO = "#777777", "#222222"

# registros del caso ECG
LIMPIOS = ("100", "101", "103")
DIFICILES = ("105", "108")
NIVELES_SNR = (12, 6, 0)

# ancho de transición (en unidades de fs / N) y atenuación [dB] teóricos de cada ventana
TEORIA_VENTANA = {"rect": (0.9, 21), "hann": (3.1, 44), "hamming": (3.3, 53)}


# ---------------------------------------------------------------- utilidades


def _figura(ancho=7.0, alto=3.0):
    """Figura sin pyplot, con ajuste automático de márgenes."""
    return Figure(figsize=(ancho, alto), layout="constrained")


def _guardar(fig, ruta):
    fig.savefig(ruta, dpi=150)


def _fmt(v):
    """Número con 6 cifras significativas; el resto se deja como texto."""
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    return v


def _csv(ruta, columnas, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(columnas)
        escritor.writerows([[_fmt(v) for v in fila] for fila in filas])


def _medir(fun, minimo=0.020, repeticiones=3):
    """Tiempo mínimo [s] de una llamada a fun.

    Cada repetición llama a fun las veces necesarias para acumular al menos `minimo`
    segundos; el resultado es el menor tiempo por llamada entre las repeticiones.
    """
    llamadas = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(llamadas):
            fun()
        dt = time.perf_counter() - t0
        if dt >= minimo:
            break
        llamadas *= 2
    mejor = dt / llamadas
    for _ in range(repeticiones - 1):
        t0 = time.perf_counter()
        for _ in range(llamadas):
            fun()
        mejor = min(mejor, (time.perf_counter() - t0) / llamadas)
    return mejor


def _pendiente(n, tiempos, n_min=128):
    """Pendiente de la recta log2(t) vs log2(N), ajustada solo para N >= n_min."""
    n, tiempos = np.asarray(n), np.asarray(tiempos, dtype=float)
    # se ignoran los puntos sin medir (nan)
    m = (n >= n_min) & np.isfinite(tiempos)
    return float(np.polyfit(np.log2(n[m]), np.log2(tiempos[m]), 1)[0])


def _cruce(x, y1, y2):
    """Valor de x donde y1 pasa a superar a y2 (interpolación log-log); nan si no ocurre."""
    d = np.log(np.asarray(y1)) - np.log(np.asarray(y2))
    pos = np.flatnonzero(d >= 0)
    if len(pos) == 0:
        return math.nan
    i = pos[0]
    if i == 0:
        return float(x[0])
    lx0, lx1 = np.log(x[i - 1]), np.log(x[i])
    return float(np.exp(lx0 - d[i - 1] * (lx1 - lx0) / (d[i] - d[i - 1])))


def _en_db(amp):
    """Amplitud en dB, con un piso para no tomar el logaritmo de cero."""
    return 20 * np.log10(np.maximum(np.abs(amp), 1e-12))


def _estilo(ax, xlabel=None, ylabel=None, titulo=None):
    ax.grid(True, alpha=0.3, linewidth=0.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if titulo:
        ax.set_title(titulo, fontsize=8)


# ---------------------------------------------------------------- parte común


def tarea_1(figuras, tablas):
    """T1 (alias medido vs predicho) y F1 (dos frecuencias, mismas muestras)."""
    fs, duracion = 10.0, 10.0
    filas = []
    for f in (3, 7, 13, 23):
        _, x = muestrear(partial(lambda t, f: np.cos(2 * np.pi * f * t), f=f), fs, duracion)
        freqs, amp = espectro(x, fs)
        medida = float(freqs[np.argmax(amp)])
        predicha = frecuencia_alias(f, fs)
        filas.append([f, predicha, medida, abs(medida - predicha)])
    _csv(
        tablas / "T1_alias.csv",
        ["f_hz", "alias_predicho_hz", "alias_medido_hz", "error_hz"],
        filas,
    )

    # señal continua (muestreada muy fino) y las muestras a fs = 10 Hz
    t_fino = np.arange(0, 1, 1 / 2000)
    fig = _figura(7, 2.8)
    ax = fig.subplots()
    ax.plot(t_fino, np.cos(2 * np.pi * 3 * t_fino), color=AZUL, lw=1.2, label="3 Hz")
    ax.plot(t_fino, np.cos(2 * np.pi * 13 * t_fino), color=NARANJA, lw=1.2, label="13 Hz")
    t, x = muestrear(lambda t: np.cos(2 * np.pi * 3 * t), fs, 1.0)
    ax.plot(t, x, "o", color=NEGRO, ms=5, label="muestras (fs = 10 Hz)")
    _estilo(ax, "Tiempo [s]", "Amplitud")
    # leyenda sobre el gráfico para no tapar las curvas
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, ncols=3)
    _guardar(fig, figuras / "F1_aliasing.png")


def tarea_2(figuras, tablas):
    """F2 (tiempos de la DFT), F3 (resolución y relleno) y F4 (fuga con ventanas)."""
    # F2: tiempos de dft (N = 2^4..2^12), np.fft.fft y la FFT propia. Las FFT se miden hasta
    # 2^20, porque con N pequeño domina el costo fijo de cada llamada y la pendiente se ve
    # recién en el régimen asintótico
    rng = np.random.default_rng(0)
    ns = 2 ** np.arange(4, 21)
    n_max_dft = 2**12
    tiempos = {"dft": [], "np.fft.fft": [], "fft propia": []}
    for n in ns:
        x = rng.standard_normal(n)
        tiempos["dft"].append(_medir(partial(dft, x)) if n <= n_max_dft else math.nan)
        tiempos["np.fft.fft"].append(_medir(partial(np.fft.fft, x)))
        tiempos["fft propia"].append(_medir(partial(fft_propia, x)))
    _csv(
        tablas / "F2_tiempos.csv",
        ["N", "t_dft_s", "t_np_fft_s", "t_fft_propia_s"],
        [[n, *(tiempos[k][i] for k in tiempos)] for i, n in enumerate(ns)],
    )
    # el ajuste usa solo el régimen asintótico de cada método
    n_minimo = {"dft": 2**7, "np.fft.fft": 2**16, "fft propia": 2**16}
    pendientes = {k: _pendiente(ns, v, n_minimo[k]) for k, v in tiempos.items()}
    _csv(
        tablas / "F2_pendientes.csv",
        ["metodo", "pendiente_log_log", "n_minimo_del_ajuste"],
        [[k, p, n_minimo[k]] for k, p in pendientes.items()],
    )
    fig = _figura(5.5, 3.4)
    ax = fig.subplots()
    for (nombre, v), color in zip(tiempos.items(), (ROJO, AZUL, VERDE), strict=True):
        ax.loglog(ns, v, "o-", color=color, ms=3, lw=1,
                  label=f"{nombre} (pend. {pendientes[nombre]:.2f})")
    ax.set_xscale("log", base=2)
    _estilo(ax, "N", "Tiempo [s]")
    ax.legend(fontsize=7)
    _guardar(fig, figuras / "F2_tiempos_dft.png")

    _resolucion(figuras, tablas)
    _fuga(figuras, tablas)


def _resolucion(figuras, tablas):
    """F3: tonos de 50 y 52 Hz con distintas duraciones y relleno con ceros."""
    fs = 1000.0
    # (duración [s], factor de relleno)
    casos = [(0.25, 1), (0.5, 1), (1.0, 1), (2.0, 1), (0.25, 8)]
    fig = _figura(7, 4.2)
    ejes = fig.subplots(2, 3).ravel()
    filas = []
    for ax, (dur, relleno) in zip(ejes, casos, strict=False):
        t = np.arange(round(fs * dur)) / fs
        x = np.cos(2 * np.pi * 50 * t) + np.cos(2 * np.pi * 52 * t)
        freqs, amp = espectro(x, fs, nfft=relleno * len(x))
        # espectro muy relleno: aproxima la transformada continua de la que la DFT toma muestras
        fd, ad = espectro(x, fs, nfft=16 * len(x))
        ax.plot(fd, ad, color=GRIS, lw=0.7, label="interpolado (16N)")
        ax.plot(freqs, amp, ".-", color=AZUL, ms=3, lw=0.8, label="bins de la DFT")
        ax.set_xlim(40, 62)
        titulo = f"T = {dur} s" + (f", nfft = {relleno}N" if relleno > 1 else "")
        _estilo(ax, "Frecuencia [Hz]", "Amplitud", titulo)
        for f in (50, 52):
            ax.axvline(f, color=ROJO, ls="--", lw=0.6)
        if dur == casos[0][0] and relleno == 1:
            ax.legend(fontsize=6, loc="upper left")
        # valle en 51 Hz medido sobre el espectro interpolado
        paso = fd[1]
        a50, a51, a52 = (ad[round(f / paso)] for f in (50, 51, 52))
        valle = float(_en_db(a51 / min(a50, a52)))
        filas.append([dur, len(x), relleno * len(x), 1 / dur, int(2 >= 1 / dur), valle])
    fig.delaxes(ejes[5])
    _guardar(fig, figuras / "F3_resolucion.png")
    _csv(
        tablas / "F3_separacion.csv",
        ["T_s", "N", "nfft", "resolucion_1_sobre_T_hz", "tonos_separados_rayleigh",
         "valle_en_51hz_db"],
        filas,
    )


def _fuga(figuras, tablas):
    """F4: tono débil de 80 Hz junto a uno fuerte de 50 Hz, con ventana rectangular y Hann."""
    fs, n = 1000.0, 1024
    t = np.arange(n) / fs
    fuerte = np.cos(2 * np.pi * 50 * t)
    x = fuerte + 1e-3 * np.cos(2 * np.pi * 80 * t)
    fig = _figura(7, 3.2)
    ax = fig.subplots()
    filas = []
    for ventana, color in (("rect", ROJO), ("hann", AZUL)):
        freqs, amp = espectro(x, fs, ventana)
        ax.plot(freqs, _en_db(amp), color=color, lw=0.9, label=ventana)
        # nivel del tono débil y fuga del tono fuerte solo, en la zona de 80 Hz
        zona = (freqs > 79) & (freqs < 81)
        con_tono = float(_en_db(amp[zona].max()))
        fuga = float(_en_db(espectro(fuerte, fs, ventana)[1][zona].max()))
        filas.append([ventana, con_tono, fuga, con_tono - fuga, int(con_tono - fuga >= 6)])
    ax.axhline(-60, color=GRIS, ls="--", lw=0.8)
    ax.text(480, -57, "tono débil: -60 dB", ha="right", fontsize=7, color=GRIS)
    ax.set_ylim(-140, 5)
    _estilo(ax, "Frecuencia [Hz]", "Amplitud [dB]")
    ax.legend(fontsize=7, loc="upper right")
    _guardar(fig, figuras / "F4_fuga.png")
    _csv(
        tablas / "F4_fuga.csv",
        ["ventana", "nivel_en_80hz_con_tono_db", "fuga_sola_en_80hz_db", "diferencia_db",
         "tono_visible"],
        filas,
    )


def tarea_3(figuras, tablas):
    """F5 (circular vs lineal) y F6 (tiempos de la convolución)."""
    # F5: promedio móvil de 5 puntos sobre una señal de 16 muestras
    n = np.arange(16)
    x = 1 + np.sin(2 * np.pi * 2 * n / 16)
    h = np.ones(5) / 5
    lineal = convolucion_directa(x, h)
    circular = convolucion_circular(x, h)
    plegada = lineal[:16].copy()
    plegada[: len(lineal) - 16] += lineal[16:]
    _csv(
        tablas / "F5_circular.csv",
        ["n", "lineal", "circular_sin_relleno", "lineal_plegada", "diferencia_con_lineal"],
        [[i, lineal[i] if i < len(lineal) else math.nan, circular[i], plegada[i],
          circular[i] - lineal[i]] for i in range(16)],
    )
    fig = _figura(7, 3.4)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.stem(np.arange(len(lineal)), lineal, linefmt=AZUL, markerfmt="o", basefmt=" ")
    _estilo(ax1, None, "Amplitud", "Convolución lineal (largo N + M - 1 = 20)")
    ax2.stem(n, circular, linefmt=ROJO, markerfmt="o", basefmt=" ", label="circular, sin relleno")
    ax2.plot(n, lineal[:16], "x", color=NEGRO, ms=5, label="lineal (primeras 16)")
    ax2.axvspan(-0.5, 3.5, color=NARANJA, alpha=0.25, label="solapamiento (M - 1 = 4)")
    _estilo(ax2, "Muestra n", "Amplitud", "Convolución circular de largo 16")
    # leyenda bajo el gráfico para no tapar las muestras
    ax2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=3)
    _guardar(fig, figuras / "F5_circular.png")

    # F6: tiempo de directa vs FFT según el largo del filtro (señal de 8192 muestras)
    rng = np.random.default_rng(1)
    senal = rng.standard_normal(8192)
    largos = np.unique(np.round(np.geomspace(2, 2048, 18)).astype(int))
    t_dir, t_fft = [], []
    for m in largos:
        filtro = rng.standard_normal(m)
        t_dir.append(_medir(partial(convolucion_directa, senal, filtro)))
        t_fft.append(_medir(partial(convolucion_fft, senal, filtro)))
    cruce = _cruce(largos, t_dir, t_fft)
    _csv(
        tablas / "F6_tiempos.csv",
        ["largo_filtro", "t_directa_s", "t_fft_s"],
        [[m, a, b] for m, a, b in zip(largos, t_dir, t_fft, strict=True)],
    )
    _csv(tablas / "F6_cruce.csv", ["largo_senal", "largo_filtro_de_cruce"], [[8192, cruce]])
    fig = _figura(5.5, 3.4)
    ax = fig.subplots()
    ax.loglog(largos, t_dir, "o-", color=ROJO, ms=4, lw=1, label="directa")
    ax.loglog(largos, t_fft, "o-", color=AZUL, ms=4, lw=1, label="por FFT")
    if not math.isnan(cruce):
        ax.axvline(cruce, color=GRIS, ls="--", lw=0.8)
        # el texto va a la izquierda de la línea para no salirse del gráfico
        ax.text(cruce, ax.get_ylim()[0] * 1.5, f"cruce ≈ {cruce:.0f} ", fontsize=7, color=GRIS,
                ha="right")
    _estilo(ax, "Largo del filtro M", "Tiempo [s]")
    ax.legend(fontsize=7)
    _guardar(fig, figuras / "F6_tiempos_convolucion.png")


def medidas_transicion(freqs, db, fc):
    """Mide la banda de transición y la atenuación de un pasabajos.

    La transición va desde que |H| baja de -1 dB hasta el primer mínimo local bajo -15 dB
    después de fc. La atenuación es el máximo de |H| [dB] más allá de ese mínimo.
    Retorna (f_menos_1db, f_nulo, ancho, atenuacion); nan si no se pueden medir.
    """
    freqs, db = np.asarray(freqs), np.asarray(db)
    bajo = np.flatnonzero(db < -1)
    minimos = np.flatnonzero((db[1:-1] < db[:-2]) & (db[1:-1] <= db[2:]) & (db[1:-1] < -15)) + 1
    minimos = minimos[freqs[minimos] > fc]
    if len(bajo) == 0 or len(minimos) == 0:
        return math.nan, math.nan, math.nan, math.nan
    f1, f_nulo = float(freqs[bajo[0]]), float(freqs[minimos[0]])
    atenuacion = float(-np.max(db[freqs > f_nulo]))
    return f1, f_nulo, f_nulo - f1, atenuacion


def tarea_4(figuras, tablas):
    """F7 y T2 (filtros según ventana y coeficientes) y F8 (chirp filtrado)."""
    fs, fc = 1000.0, 100.0
    fig = _figura(7, 3.2)
    ejes = fig.subplots(1, 3, sharey=True)
    filas = []
    for ax, ventana in zip(ejes, ("rect", "hamming", "hann"), strict=True):
        for n_coef, color in zip((21, 51, 101, 201), (ROJO, NARANJA, VERDE, AZUL), strict=True):
            freqs, H = respuesta_frecuencia(fir_pasabajos(fc, fs, n_coef, ventana), fs)
            db = _en_db(H)
            ax.plot(freqs, db, color=color, lw=0.8, label=f"N = {n_coef}")
            f1, f_nulo, ancho, aten = medidas_transicion(freqs, db, fc)
            k, a_teo = TEORIA_VENTANA[ventana]
            filas.append([ventana, n_coef, f1, f_nulo, ancho, k * fs / n_coef, aten, a_teo])
        ax.set_ylim(-110, 5)
        _estilo(ax, "Frecuencia [Hz]", None, ventana)
    ejes[0].set_ylabel("|H(f)| [dB]")
    ejes[0].legend(fontsize=6, loc="lower left")
    _guardar(fig, figuras / "F7_respuesta_filtros.png")
    _csv(
        tablas / "T2_filtros.csv",
        ["ventana", "n_coef", "f_menos_1db_hz", "f_primer_nulo_hz", "ancho_medido_hz",
         "ancho_teorico_hz", "atenuacion_medida_db", "atenuacion_teorica_db"],
        filas,
    )

    # F8: chirp de 0 a 500 Hz en 5 s (f(t) = 100 t) antes y después del pasabajos
    duracion = 5.0
    t = np.arange(round(fs * duracion)) / fs
    chirp = np.cos(2 * np.pi * 50 * t**2)
    h = fir_pasabajos(fc, fs, 101)
    salida = filtrar(chirp, h)
    t_corte = fc / 100
    # ganancia medida en tramos de 0.5 s contra la teórica del filtro (f_inst = 100 t)
    freqs, H = respuesta_frecuencia(h, fs)
    filas = []
    for k in range(10):
        tramo = slice(max(k * 500, 60), min((k + 1) * 500, len(t) - 60))
        f_inst = 100 * t[tramo]
        medida = np.sqrt(np.mean(salida[tramo] ** 2) / np.mean(chirp[tramo] ** 2))
        teorica = np.sqrt(np.mean(np.interp(f_inst, freqs, np.abs(H)) ** 2))
        filas.append([0.5 * k, 0.5 * (k + 1), f_inst.mean(), medida, teorica])

    # las dos señales se muestran hasta 2 s (200 Hz), donde la oscilación se distingue
    fig = _figura(7, 5.2)
    ax1, ax2, ax3 = fig.subplots(3, 1)
    inicio = t <= 2.0
    ax1.plot(t[inicio], chirp[inicio], color=GRIS, lw=0.5)
    ax2.plot(t[inicio], salida[inicio], color=AZUL, lw=0.5)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 2)
    _estilo(ax1, None, "Amplitud", "Chirp de 0 a 500 Hz en 5 s (primeros 2 s)")
    _estilo(ax2, "Tiempo [s]", "Amplitud", "Salida del pasabajos de 100 Hz (101 coeficientes)")
    # ganancia del filtro a lo largo de todo el chirp
    ax3.plot(t, _en_db(np.interp(100 * t, freqs, np.abs(H))), color=NEGRO, lw=1,
             label="teórica |H(f(t))|")
    centros = [0.5 * (k + 0.5) for k in range(10)]
    ax3.plot(centros, [_en_db(f[4]) for f in filas], "s", mfc="none", color=NEGRO, ms=7,
             label="teórica promediada en cada tramo")
    ax3.plot(centros, [_en_db(f[3]) for f in filas], "o", color=ROJO, ms=4,
             label="medida (tramos de 0.5 s)")
    ax3.set_ylim(-100, 5)
    ax3.set_xlim(0, duracion)
    ax3.legend(fontsize=7)
    _estilo(ax3, "Tiempo [s]", "Ganancia [dB]", "Ganancia a lo largo del chirp")
    for ax in (ax1, ax2, ax3):
        ax.axvline(t_corte, color=ROJO, ls="--", lw=0.8)
    ax2.text(t_corte + 0.03, 0.8, "f = 100 Hz", color=ROJO, fontsize=7)
    _guardar(fig, figuras / "F8_chirp.png")
    _csv(
        tablas / "F8_chirp.csv",
        ["t_inicio_s", "t_fin_s", "frecuencia_media_hz", "ganancia_medida", "ganancia_teorica"],
        filas,
    )


# ---------------------------------------------------------------- caso ECG


def _datos_ecg(sintetico, ruta):
    """Registros y ruidos del caso ECG.

    Retorna (limpios, dificiles, bw, ma): los dos primeros son diccionarios
    nombre -> (x [mV], fs [Hz], latidos). Con sintetico=True no se descarga nada.
    """
    if not sintetico:
        descargar_datos(ruta)
        limpios = {n: leer_registro(n, ruta) for n in LIMPIOS}
        dificiles = {n: leer_registro(n, ruta) for n in DIFICILES}
        return limpios, dificiles, leer_ruido("bw", ruta), leer_ruido("ma", ruta)

    fs = 360
    limpios = {}
    for i, fc in enumerate((60, 70, 80)):
        x, r = ecg_sintetico(fs, 60, fc, 0.05, semilla=i)
        limpios[f"sint{i + 1}"] = (x, fs, r)
    bw, ma = ruidos_sinteticos(fs * 60, fs, semilla=10)
    # los difíciles son ECG sintéticos con mucho ruido ya incluido
    dificiles = {}
    for i, snr in enumerate((-9, -12)):
        s, r = ecg_sintetico(fs, 60, 75, 0.08, semilla=20 + i)
        x, _ = contaminar(s - s.mean(), bw, ma, snr, fs)
        dificiles[f"sint_dificil{i + 1}"] = (x, fs, r)
    return limpios, dificiles, bw, ma


def _espectro_promediado(x, fs, tramo=8192):
    """Espectro de amplitud promediando tramos de 50 % de solapamiento (ventana Hann)."""
    paso = tramo // 2
    potencias = []
    for ini in range(0, len(x) - tramo + 1, paso):
        freqs, amp = espectro(x[ini : ini + tramo], fs, "hann")
        potencias.append(amp**2)
    return freqs, np.sqrt(np.mean(potencias, axis=0))


def _tramo(n, fs, inicio_s, duracion_s):
    """Rango de muestras de duracion_s segundos desde inicio_s, ajustado al largo n."""
    largo = min(round(duracion_s * fs), n)
    ini = min(round(inicio_s * fs), n - largo)
    return slice(ini, ini + largo)


def espectros_ecg(figuras, nombre, x, fs, bw, ma):
    """F9: espectros del ECG limpio, de cada ruido y de la mezcla a 6 dB."""
    n = min(len(x), 2**17)
    s = x[:n] - x[:n].mean()
    # componentes del ruido con el mismo peso con que entran a la mezcla
    comps = {
        "deriva (bw)": ruido_unitario(bw, n),
        "muscular (ma)": ruido_unitario(ma, n),
        "red 50 y 150 Hz": ruido_unitario(ruido_red(n, fs), n),
    }
    suma = sum(comps.values())
    escala = np.std(escalar_a_snr(s, suma, 6)) / np.std(suma)
    fig = _figura(7, 3.6)
    ax = fig.subplots()
    curvas = [("ECG limpio", s, NEGRO)]
    curvas += [(k, v * escala, c) for (k, v), c in zip(comps.items(), (AZUL, NARANJA, VERDE), strict=True)]
    curvas += [("mezcla (6 dB)", s + suma * escala, GRIS)]
    for etiqueta, senal, color in curvas:
        freqs, amp = _espectro_promediado(senal, fs)
        ax.plot(freqs[1:], _en_db(amp[1:]), color=color, lw=0.9, label=etiqueta)
    ax.axvspan(5, 25, color=ROJO, alpha=0.12, label="banda del QRS (5-25 Hz)")
    for f in (0.5, 40):
        ax.axvline(f, color=MORADO, ls=":", lw=0.9)
    ax.text(0.55, -112, "0.5 Hz", fontsize=7, color=MORADO)
    ax.text(42, -112, "40 Hz", fontsize=7, color=MORADO)
    ax.set_xscale("log")
    ax.set_xlim(0.1, fs / 2)
    ax.set_ylim(-120, 5)
    _estilo(ax, "Frecuencia [Hz]", "Amplitud [dB]", f"Registro {nombre}")
    ax.legend(fontsize=6, ncols=2, loc="upper right")
    _guardar(fig, figuras / "F9_espectros_ecg.png")


def _potencia_bajo(x, fs, f_max=0.5):
    """Suma de |X|^2 de las componentes bajo f_max Hz (con la FFT de NumPy)."""
    X = np.fft.rfft(x - np.mean(x))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    return float(np.sum(np.abs(X[freqs < f_max]) ** 2))


def comparar_linea_base(figuras, tablas, nombre, x, fs, lat, bw):
    """F10 y T3: tres métodos para quitar la deriva, con calidad, distorsión y costo."""
    s = x - x.mean()
    # solo deriva, a 6 dB, para comparar los métodos de línea base
    deriva = escalar_a_snr(s, ruido_unitario(bw, len(s)), 6)
    xd = s + deriva
    # ventanas alrededor de cada QRS para medir la distorsión
    mascara = np.zeros(len(s), dtype=bool)
    for r in lat:
        mascara[max(0, r - round(0.08 * fs)) : r + round(0.25 * fs)] = True
    descripcion = {
        "mediana": f"{n_coef_requerido_mediana(fs)} muestras",
        "promedio": f"{round(fs) | 1} muestras",
        "fir": f"{n_coef_requerido(0.5, fs)} coeficientes",
    }
    filas, salidas = [], {}
    for metodo in METODOS_BASE:
        y = quitar_linea_base(xd, fs, metodo)
        tiempo = _medir(partial(quitar_linea_base, xd, fs, metodo), minimo=0.0, repeticiones=1)
        # fracción de la potencia bajo 0.5 Hz de la entrada que sigue en la salida
        residual = 100 * _potencia_bajo(y, fs) / _potencia_bajo(xd, fs)
        # distorsión: el método aplicado a la señal sin ruido, solo cerca de los QRS
        y0 = quitar_linea_base(s, fs, metodo)
        distorsion = 100 * np.sqrt(np.mean((y0 - s)[mascara] ** 2) / np.mean(s[mascara] ** 2))
        filas.append([metodo, descripcion[metodo], tiempo, snr_db(s, y), residual, distorsion])
        salidas[metodo] = y
    _csv(
        tablas / "T3_linea_base.csv",
        ["metodo", "tamano", "tiempo_s", "snr_db_despues", "potencia_residual_bajo_0_5hz_pct",
         "distorsion_qrs_pct"],
        filas,
    )

    tramo = _tramo(len(s), fs, 60, 20)
    t = np.arange(len(s))[tramo] / fs
    fig = _figura(7, 4.2)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.plot(t, xd[tramo], color=GRIS, lw=0.6, label="señal con deriva")
    ax1.plot(t, deriva[tramo], color=NEGRO, lw=1.4, label="deriva real")
    for metodo, color in zip(METODOS_BASE, (AZUL, NARANJA, VERDE), strict=True):
        ax1.plot(t, (xd - salidas[metodo])[tramo], color=color, lw=0.9, label=f"estimada: {metodo}")
        ax2.plot(t, (salidas[metodo] - s)[tramo], color=color, lw=0.7, label=metodo)
    _estilo(ax1, None, "Amplitud [mV]", f"Registro {nombre}: línea base estimada")
    _estilo(ax2, "Tiempo [s]", "Error [mV]", "Señal sin deriva menos la señal limpia de referencia")
    ax1.legend(fontsize=6, ncols=3, loc="upper right")
    ax2.legend(fontsize=6, ncols=3, loc="upper right")
    _guardar(fig, figuras / "F10_linea_base.png")


def n_coef_requerido_mediana(fs):
    """Texto con las dos ventanas de la mediana en cascada (200 ms y 600 ms)."""
    return f"{round(0.2 * fs) | 1} y {round(0.6 * fs) | 1}"


def evaluar_registros(tablas, limpios, dificiles, bw, ma):
    """T4 y T5: SNR antes y después, y Se y VPP por registro y por nivel de ruido.

    Retorna un diccionario nombre -> (y, detecciones, etapas) de la condición sin ruido
    agregado, para las figuras de detección.
    """
    filas_snr, filas_det, guardados = [], [], {}
    for nombre, (x, fs, lat) in {**limpios, **dificiles}.items():
        # condición sin ruido agregado
        y = limpiar(x, fs)
        det, etapas = pan_tompkins(y, fs)
        ev = evaluar(det, lat, fs)
        guardados[nombre] = (y, det, etapas)
        filas_det.append([nombre, "sin ruido agregado", *_celdas(ev), error_fc_medio(det, lat, fs)])
        if nombre not in limpios:
            continue
        # contaminación controlada: bw, ma y red a cada SNR
        s = x - x.mean()
        ys = limpiar(s, fs)
        techo = snr_db(s, ys)
        for nivel in NIVELES_SNR:
            xc, _ = contaminar(s, bw, ma, nivel, fs)
            yc = limpiar(xc, fs)
            detc, _ = pan_tompkins(yc, fs)
            ev = evaluar(detc, lat, fs)
            # ruido que queda: diferencia entre limpiar la señal contaminada y la limpia
            snr_ruido = snr_db(s, s + yc - ys)
            filas_snr.append([nombre, nivel, snr_db(s, xc), snr_db(s, yc), snr_ruido, techo])
            filas_det.append([nombre, f"{nivel} dB", *_celdas(ev), error_fc_medio(detc, lat, fs)])
        print(f"  registro {nombre} listo", flush=True)
    _csv(
        tablas / "T4_snr.csv",
        ["registro", "snr_objetivo_db", "snr_antes_db", "snr_despues_db", "snr_ruido_residual_db",
         "techo_snr_db"],
        filas_snr,
    )
    _csv(
        tablas / "T5_deteccion.csv",
        ["registro", "condicion", "TP", "FP", "FN", "Se", "VPP", "error_fc_medio_lpm"],
        filas_det,
    )
    return guardados


def _celdas(ev):
    return [ev["TP"], ev["FP"], ev["FN"], ev["Se"], ev["VPP"]]


def figura_pan_tompkins(figuras, nombre, x, fs, lat, guardado):
    """F11: etapas del detector sobre un tramo de 5 s."""
    y, det, etapas = guardado
    tramo = _tramo(len(x), fs, 10, 5)
    t = np.arange(len(x))[tramo] / fs
    paneles = [
        ("ECG limpio [mV]", y),
        ("Pasabanda 5-15 Hz", etapas["pasabanda"]),
        ("Derivada", etapas["derivada"]),
        ("Cuadrado", etapas["cuadrado"]),
        ("Integrada (150 ms)", etapas["integrada"]),
    ]
    fig = _figura(7, 6)
    ejes = fig.subplots(len(paneles), 1, sharex=True)
    en_tramo = det[(det >= tramo.start) & (det < tramo.stop)]
    for ax, (titulo, senal) in zip(ejes, paneles, strict=True):
        ax.plot(t, senal[tramo], color=AZUL, lw=0.7)
        for p in en_tramo:
            ax.axvline(p / fs, color=ROJO, lw=0.7, ls="--")
        _estilo(ax, None, titulo)
        ax.yaxis.label.set_size(7)
    ref = lat[(lat >= tramo.start) & (lat < tramo.stop)]
    ejes[0].plot(ref / fs, np.full(len(ref), y[tramo].min()), "^", color=VERDE, ms=4,
                 label="anotación")
    ejes[0].plot([], [], color=ROJO, ls="--", label="detección")
    ejes[0].legend(fontsize=6, loc="upper right", ncols=2)
    ejes[-1].set_xlabel("Tiempo [s]")
    fig.suptitle(f"Registro {nombre}", fontsize=8)
    _guardar(fig, figuras / "F11_pan_tompkins.png")


def _inicio_con_mas_errores(errores, n, fs, duracion):
    """Muestra de inicio de la ventana de `duracion` s con más errores."""
    largo = round(duracion * fs)
    if len(errores) == 0:
        return 0
    errores = np.sort(errores)
    cuenta = np.searchsorted(errores, errores + largo) - np.arange(len(errores))
    i = int(np.argmax(cuenta))
    return int(max(0, min(errores[i] - round(0.5 * fs), n - largo)))


def figuras_fallas(figuras, tablas, dificiles, guardados):
    """F12 (tramos de falla con FP y FN) y los errores por registro difícil."""
    fig = _figura(7, 5.2)
    ejes = fig.subplots(len(dificiles), 1)
    ejes = np.atleast_1d(ejes)
    filas = []
    for ax, (nombre, (x, fs, lat)) in zip(ejes, dificiles.items(), strict=True):
        y, det, _ = guardados[nombre]
        aciertos, fp, fn = emparejar(det, lat, fs)
        ini = _inicio_con_mas_errores(np.concatenate([fp, fn]), len(y), fs, 10)
        tramo = slice(ini, ini + round(10 * fs))
        t = np.arange(len(y))[tramo] / fs
        ax.plot(t, y[tramo], color=GRIS, lw=0.6)
        for pos, marca, color, etiqueta in (
            (aciertos, "o", VERDE, "acierto"),
            (fp, "x", ROJO, "falso positivo"),
            (fn, "v", AZUL, "falso negativo"),
        ):
            pos = pos[(pos >= tramo.start) & (pos < tramo.stop)]
            ax.plot(pos / fs, y[pos], marca, color=color, ms=5, label=f"{etiqueta} ({len(pos)})")
        ax.legend(fontsize=6, ncols=3, loc="upper right")
        _estilo(ax, "Tiempo [s]", "ECG limpio [mV]", f"Registro {nombre}: tramo con más errores")
        # lista completa de errores del registro
        for e, tipo in [(p, "FP") for p in fp] + [(p, "FN") for p in fn]:
            filas.append([nombre, tipo, e, e / fs])
    _guardar(fig, figuras / "F12_fallas.png")
    _csv(tablas / "F12_errores.csv", ["registro", "tipo", "muestra", "tiempo_s"], filas)


def figura_frecuencia_cardiaca(figuras, tablas, limpios, dificiles, guardados):
    """F13: frecuencia cardíaca instantánea detectada contra la anotada."""
    todos = {**limpios, **dificiles}
    filas = []
    for nombre, (x, fs, lat) in todos.items():
        det = guardados[nombre][1]
        _, fc_det = frecuencia_cardiaca(det, fs)
        _, fc_ref = frecuencia_cardiaca(lat, fs)
        filas.append([nombre, float(np.mean(fc_det)), float(np.mean(fc_ref)),
                      error_fc_medio(det, lat, fs)])
    _csv(
        tablas / "F13_fc.csv",
        ["registro", "fc_media_detectada_lpm", "fc_media_anotada_lpm", "error_fc_medio_lpm"],
        filas,
    )
    # un registro limpio y uno difícil
    elegidos = [next(iter(limpios)), next(iter(dificiles))]
    fig = _figura(7, 4.4)
    ejes = fig.subplots(2, 1)
    for ax, nombre in zip(ejes, elegidos, strict=True):
        x, fs, lat = todos[nombre]
        det = guardados[nombre][1]
        _, fp, fn = emparejar(det, lat, fs)
        ini = _inicio_con_mas_errores(np.concatenate([fp, fn]), len(x), fs, 120)
        fin = ini + round(120 * fs)
        valores = []
        for r, color, marca, etiqueta in ((lat, NARANJA, "o", "anotada"), (det, AZUL, "-", "detectada")):
            t, fc = frecuencia_cardiaca(r, fs)
            dentro = (t * fs >= ini) & (t * fs < fin)
            valores.append(fc[dentro])
            if marca == "-":
                ax.plot(t[dentro], fc[dentro], color=color, lw=0.9, label=etiqueta)
            else:
                ax.plot(t[dentro], fc[dentro], marca, color=color, ms=3, label=etiqueta)
        # el eje se ajusta a los datos del tramo
        todos_los_valores = np.concatenate(valores)
        ax.set_ylim(max(0, todos_los_valores.min() - 10), min(300, todos_los_valores.max() + 15))
        ax.legend(fontsize=6, loc="upper right", ncols=2)
        _estilo(ax, "Tiempo [s]", "FC [lpm]", f"Registro {nombre}")
    _guardar(fig, figuras / "F13_frecuencia_cardiaca.png")


def _ganancia_db(h, f, fs):
    """Ganancia [dB] del filtro h a la frecuencia f [Hz], evaluando la DTFT en ese punto."""
    n = np.arange(len(h))
    return float(_en_db(np.sum(h * np.exp(-2j * np.pi * f / fs * n))))


def tabla_red(tablas, fs=360.0):
    """T6: ganancia del pasabajos de 40 Hz, del rechazabanda 48-52 Hz y de la cadena."""
    h_pb = fir_pasabajos(40, fs, n_coef_requerido(10, fs))
    h_red = fir_rechazabanda(48, 52, fs, n_coef_requerido(2, fs))
    filas = []
    for f in (5, 15, 25, 40, 50, 60, 150):
        g_pb, g_red = _ganancia_db(h_pb, f, fs), _ganancia_db(h_red, f, fs)
        # la cadena es la cascada de los dos: las ganancias en dB se suman
        filas.append([f, g_pb, g_red, g_pb + g_red])
    _csv(
        tablas / "T6_red.csv",
        ["frecuencia_hz", "pasabajos_40hz_db", "rechazabanda_48_52hz_db", "cadena_db"],
        filas,
    )


def caso_ecg(figuras, tablas, sintetico, ruta):
    """Todos los experimentos del caso ECG (F9-F13, T3-T6)."""
    tabla_red(tablas)
    limpios, dificiles, bw, ma = _datos_ecg(sintetico, ruta)
    primero = next(iter(limpios))
    x, fs, lat = limpios[primero]
    print(f"  datos listos ({'sintéticos' if sintetico else 'MIT-BIH'})", flush=True)
    espectros_ecg(figuras, primero, x, fs, bw, ma)
    comparar_linea_base(figuras, tablas, primero, x, fs, lat, bw)
    print("  líneas base comparadas", flush=True)
    guardados = evaluar_registros(tablas, limpios, dificiles, bw, ma)
    figura_pan_tompkins(figuras, primero, x, fs, lat, guardados[primero])
    figuras_fallas(figuras, tablas, dificiles, guardados)
    figura_frecuencia_cardiaca(figuras, tablas, limpios, dificiles, guardados)


# ---------------------------------------------------------------- informe y entrada


def copiar_figuras(figuras, destino="informe/figuras"):
    """Copia las figuras PNG a la carpeta que usa el informe. Retorna la lista copiada."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    copiadas = []
    for png in sorted(Path(figuras).glob("*.png")):
        # se copia el contenido, así el informe siempre muestra la última versión
        (destino / png.name).write_bytes(png.read_bytes())
        copiadas.append(destino / png.name)
    return copiadas


def main(argv=None):
    """Punto de entrada del servicio lab1. Retorna 0 si termina bien."""
    parser = argparse.ArgumentParser(
        prog="psi-lab1",
        description="Regenera las figuras y tablas del Laboratorio 1.",
    )
    parser.add_argument("--sintetico", action="store_true", help="usa solo señales sintéticas")
    parser.add_argument(
        "--sin-informe", action="store_true", help="no copia las figuras al informe"
    )
    parser.add_argument("--salida", default="resultados", help="carpeta de resultados")
    parser.add_argument("--datos", default="data", help="carpeta de datos de MIT-BIH")
    parser.add_argument("--informe", default="informe", help="carpeta del informe")
    args = parser.parse_args(argv)

    # carpetas de salida
    salida = Path(args.salida)
    figuras, tablas = salida / "figuras", salida / "tablas"
    figuras.mkdir(parents=True, exist_ok=True)
    tablas.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.frameon": False})

    for nombre, paso in (
        ("1. Muestreo y aliasing", lambda: tarea_1(figuras, tablas)),
        ("2. DFT, resolución y fuga", lambda: tarea_2(figuras, tablas)),
        ("3. Convolución", lambda: tarea_3(figuras, tablas)),
        ("4. Filtros FIR", lambda: tarea_4(figuras, tablas)),
        ("A. Caso ECG", lambda: caso_ecg(figuras, tablas, args.sintetico, args.datos)),
    ):
        t0 = time.perf_counter()
        print(f"{nombre} ...", flush=True)
        paso()
        print(f"{nombre}: listo en {time.perf_counter() - t0:.1f} s", flush=True)

    print("Resultados en", salida.resolve())
    # con señales sintéticas no se tocan las figuras del informe
    if not args.sin_informe and not args.sintetico:
        # el informe en Markdown usa su propia copia de las figuras
        destino = Path(args.informe) / "figuras"
        print(len(copiar_figuras(figuras, destino)), "figuras copiadas a", destino.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
