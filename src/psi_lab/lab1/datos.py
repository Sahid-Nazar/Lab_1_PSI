"""Datos del caso ECG: descarga de MIT-BIH, lectura y señales sintéticas."""

import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from psi_lab.lab1.filtros import filtrar, fir_pasabanda

# registros limpios y difíciles de la base de arritmias, y los ruidos de la base de estrés
REGISTROS_MITDB = ["100", "101", "103", "105", "108"]
REGISTROS_NSTDB = ["bw", "ma"]

# símbolos de anotación que corresponden a un latido
SIMBOLOS_LATIDO = frozenset("NLRBAaJSVrFejnE/fQ?")

# onda: (desfase respecto al pico R [s], amplitud [mV], ancho [s])
_ONDAS = {
    "P": (-0.20, 0.15, 0.025),
    "Q": (-0.035, -0.10, 0.008),
    "R": (0.0, 1.0, 0.010),
    "S": (0.035, -0.20, 0.010),
    "T": (0.28, 0.30, 0.050),
}


@contextmanager
def _sin_avisos_de_wfdb():
    """Silencia el aviso de nombres antiguos de wfdb (rdrecord, rdann).

    Se usan esos nombres porque existen desde wfdb 4.1; los nuevos tienen otra firma.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


def _archivos_completos(carpeta, registros, extensiones):
    return all((Path(carpeta) / f"{r}.{e}").exists() for r in registros for e in extensiones)


def descargar_datos(ruta="data"):
    """Descarga de PhysioNet los registros del laboratorio a ruta/mitdb y ruta/nstdb.

    Solo baja los registros necesarios y no repite la descarga si los archivos ya existen.
    """
    import wfdb

    ruta = Path(ruta)
    bases = [
        ("mitdb", REGISTROS_MITDB, ("dat", "hea", "atr")),
        ("nstdb", REGISTROS_NSTDB, ("dat", "hea")),
    ]
    for base, registros, extensiones in bases:
        carpeta = ruta / base
        if _archivos_completos(carpeta, registros, extensiones):
            continue
        carpeta.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database(base, str(carpeta), records=registros)
        if not _archivos_completos(carpeta, registros, extensiones):
            raise RuntimeError(f"la descarga de {base} quedó incompleta")


def leer_registro(nombre, ruta="data"):
    """Lee un registro de MIT-BIH.

    nombre: p. ej. "100". ruta: carpeta de datos. Retorna (x [mV] del canal 0,
    fs [Hz], latidos [índices de muestra]) con solo las anotaciones de latido.
    """
    import wfdb

    base = str(Path(ruta) / "mitdb" / nombre)
    with _sin_avisos_de_wfdb():
        registro = wfdb.rdrecord(base)
        anotacion = wfdb.rdann(base, "atr")
    x = np.asarray(registro.p_signal[:, 0], dtype=float)
    # se descartan anotaciones que no son latidos (ritmo, ruido, etc.)
    es_latido = np.array([s in SIMBOLOS_LATIDO for s in anotacion.symbol], dtype=bool)
    latidos = np.asarray(anotacion.sample, dtype=int)[es_latido]
    return x, float(registro.fs), latidos


def leer_ruido(nombre, ruta="data"):
    """Canal 0 [mV] de un registro de ruido de nstdb ("bw" o "ma")."""
    import wfdb

    with _sin_avisos_de_wfdb():
        registro = wfdb.rdrecord(str(Path(ruta) / "nstdb" / nombre))
    return np.asarray(registro.p_signal[:, 0], dtype=float)


def ecg_sintetico(fs=360, duracion=60, fc_lpm=70, variabilidad=0.05, semilla=0):
    """ECG sintético: cada latido es una suma de gaussianas (ondas P, Q, R, S, T).

    fs: frecuencia de muestreo [Hz]. duracion: [s]. fc_lpm: frecuencia cardíaca media [lpm].
    variabilidad: desviación relativa del intervalo RR. Retorna (x [mV], r_muestras).
    """
    rng = np.random.default_rng(semilla)
    n = round(fs * duracion)
    t = np.arange(n) / fs
    rr_medio = 60 / fc_lpm
    # instantes de los picos R, con RR variable
    instantes = [0.4]
    while True:
        rr = max(rr_medio * (1 + variabilidad * rng.standard_normal()), 0.5 * rr_medio)
        if instantes[-1] + rr >= duracion - 0.2:
            break
        instantes.append(instantes[-1] + rr)
    x = np.zeros(n)
    for tr in instantes:
        # solo se evalúa cerca del latido
        i0, i1 = max(0, int((tr - 0.6) * fs)), min(n, int((tr + 0.7) * fs))
        dt = t[i0:i1] - tr
        for desfase, amplitud, ancho in _ONDAS.values():
            x[i0:i1] += amplitud * np.exp(-0.5 * ((dt - desfase) / ancho) ** 2)
    r_muestras = np.round(np.array(instantes) * fs).astype(int)
    return x, r_muestras


def ruidos_sinteticos(n, fs, semilla=0):
    """Ruidos de prueba de largo n. Retorna (bw, ma).

    bw: deriva de línea base, suma de senoidales bajo 0.5 Hz. ma: ruido muscular, ruido
    blanco filtrado a banda ancha (10-150 Hz) con desviación estándar 1.
    """
    rng = np.random.default_rng(semilla)
    t = np.arange(n) / fs
    # deriva: tres senoidales lentas con fase aleatoria
    bw = np.zeros(n)
    for f, a in zip((0.15, 0.30, 0.45), (1.0, 0.6, 0.4), strict=True):
        bw += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    # músculo: ruido blanco pasado por un pasabanda ancho
    ma = filtrar(rng.standard_normal(n), fir_pasabanda(10, 150, fs, 101))
    ma /= np.std(ma)
    return bw, ma
