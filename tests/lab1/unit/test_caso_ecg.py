"""Pruebas unitarias del caso ECG (datos sintÃ©ticos, sin internet)."""

import math
from pathlib import Path

import numpy as np
import pytest

from psi_lab.lab1 import datos
from psi_lab.lab1.caso_ecg import (
    contaminar,
    emparejar,
    error_fc_medio,
    escalar_a_snr,
    evaluar,
    frecuencia_cardiaca,
    limpiar,
    linea_base_mediana,
    mediana_movil,
    n_coef_requerido,
    pan_tompkins,
    quitar_linea_base,
    ruido_red,
    ruido_unitario,
    snr_db,
)
from psi_lab.lab1.datos import ecg_sintetico, ruidos_sinteticos

FS = 360


def ecg_con_ruidos(duracion=30, semilla=0):
    """ECG sintÃ©tico sin media y dos ruidos sintÃ©ticos del mismo largo."""
    s, r = ecg_sintetico(FS, duracion, semilla=semilla)
    bw, ma = ruidos_sinteticos(len(s), FS, semilla=semilla + 1)
    return s - s.mean(), r, bw, ma


# ------------------------------------------------------------------ datos sintÃ©ticos


def test_ecg_sintetico_es_reproducible():
    x1, r1 = ecg_sintetico(FS, 20, semilla=3)
    x2, r2 = ecg_sintetico(FS, 20, semilla=3)
    x3, _ = ecg_sintetico(FS, 20, semilla=4)
    assert np.array_equal(x1, x2)
    assert np.array_equal(r1, r2)
    assert not np.array_equal(x1, x3)


def test_ecg_sintetico_picos_y_frecuencia():
    x, r = ecg_sintetico(FS, 60, fc_lpm=70)
    assert len(x) == FS * 60
    # cada marca R es un mÃ¡ximo local de la seÃ±al
    for p in r:
        ventana = x[max(0, p - 5) : p + 6]
        assert x[p] == ventana.max()
    # la frecuencia cardÃ­aca media es la pedida
    fc = 60 / (np.mean(np.diff(r)) / FS)
    assert fc == pytest.approx(70, rel=0.03)


def test_ruidos_sinteticos():
    n = 20 * FS
    bw, ma = ruidos_sinteticos(n, FS, semilla=0)
    assert len(bw) == len(ma) == n
    # la deriva tiene casi toda su energÃ­a bajo 0.5 Hz
    potencia = np.abs(np.fft.rfft(bw)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / FS)
    assert potencia[freqs < 0.5].sum() / potencia.sum() > 0.99
    # el ruido muscular tiene desviaciÃ³n estÃ¡ndar 1 y casi nada bajo 5 Hz
    assert np.std(ma) == pytest.approx(1.0)
    pot_ma = np.abs(np.fft.rfft(ma)) ** 2
    assert pot_ma[freqs < 5].sum() / pot_ma.sum() < 0.01


def test_simbolos_de_latido():
    for simbolo in "NLRVAF/":
        assert simbolo in datos.SIMBOLOS_LATIDO
    for simbolo in '+~|"x[]!':
        assert simbolo not in datos.SIMBOLOS_LATIDO


def test_descargar_datos_no_repite_si_los_archivos_existen(tmp_path, monkeypatch):
    import wfdb

    for registro in datos.REGISTROS_MITDB:
        for ext in ("dat", "hea", "atr"):
            (tmp_path / "mitdb").mkdir(exist_ok=True)
            (tmp_path / "mitdb" / f"{registro}.{ext}").touch()
    for registro in datos.REGISTROS_NSTDB:
        for ext in ("dat", "hea"):
            (tmp_path / "nstdb").mkdir(exist_ok=True)
            (tmp_path / "nstdb" / f"{registro}.{ext}").touch()

    def no_debe_llamarse(*args, **kwargs):
        raise AssertionError("no deberÃ­a descargar de nuevo")

    monkeypatch.setattr(wfdb, "dl_database", no_debe_llamarse)
    datos.descargar_datos(tmp_path)


def test_descargar_datos_pide_solo_los_registros_necesarios(tmp_path, monkeypatch):
    import wfdb

    llamadas = []

    def falsa(base, carpeta, records=None, **kwargs):
        llamadas.append((base, records))
        for registro in records:
            for ext in ("dat", "hea", "atr"):
                (Path(carpeta) / f"{registro}.{ext}").touch()

    monkeypatch.setattr(wfdb, "dl_database", falsa)
    datos.descargar_datos(tmp_path)
    assert llamadas == [
        ("mitdb", datos.REGISTROS_MITDB),
        ("nstdb", datos.REGISTROS_NSTDB),
    ]


RUTA_DATOS = Path(__file__).resolve().parents[3] / "data"


@pytest.mark.skipif(not (RUTA_DATOS / "mitdb" / "100.hea").exists(), reason="datos no descargados")
def test_leer_registro_real():
    x, fs, latidos = datos.leer_registro("100", RUTA_DATOS)
    assert fs == 360
    assert x.ndim == 1
    assert np.all(np.diff(latidos) > 0)
    assert 0 <= latidos[0] and latidos[-1] < len(x)


# ------------------------------------------------------------------ contaminaciÃ³n y SNR


@pytest.mark.parametrize("objetivo", [12, 6, 0, -3])
def test_contaminar_logra_el_snr_pedido(objetivo):
    s, _, bw, ma = ecg_con_ruidos()
    x, r = contaminar(s, bw, ma, objetivo, FS)
    assert snr_db(s, x) == pytest.approx(objetivo, abs=0.01)
    assert np.allclose(x - s, r)


@pytest.mark.parametrize("largo_ruido", [FS, 100 * FS])
def test_contaminar_con_ruidos_mas_cortos_y_mas_largos(largo_ruido):
    s, _, _, _ = ecg_con_ruidos(duracion=30)
    bw, ma = ruidos_sinteticos(largo_ruido, FS, semilla=5)
    x, r = contaminar(s, bw, ma, 6, FS)
    assert len(x) == len(r) == len(s)
    assert snr_db(s, x) == pytest.approx(6, abs=0.01)


def test_contaminar_incluye_la_red_de_50_y_150_hz():
    s, _, bw, ma = ecg_con_ruidos(duracion=20)
    _, r = contaminar(s, bw, ma, 0, FS)
    espectro = np.abs(np.fft.rfft(r))
    freqs = np.fft.rfftfreq(len(r), 1 / FS)
    # los picos de red sobresalen del resto del ruido
    resto = np.median(espectro)
    assert espectro[np.argmin(np.abs(freqs - 50))] > 20 * resto
    assert espectro[np.argmin(np.abs(freqs - 150))] > 20 * resto


def test_ruido_red_amplitudes():
    n = 10 * FS
    r = ruido_red(n, FS)
    amp = np.abs(np.fft.rfft(r)) * 2 / n
    freqs = np.fft.rfftfreq(n, 1 / FS)
    assert amp[np.argmin(np.abs(freqs - 50))] == pytest.approx(1.0, rel=1e-6)
    assert amp[np.argmin(np.abs(freqs - 150))] == pytest.approx(1 / 3, rel=1e-6)


def test_snr_db_valor_teorico():
    t = np.arange(FS * 2) / FS
    # 5 Hz y 7 Hz tienen ciclos enteros en 2 s, asÃ­ que la potencia es A^2 / 2
    ref = 2.0 * np.sin(2 * np.pi * 5 * t)
    ruido = 0.2 * np.cos(2 * np.pi * 7 * t)
    assert snr_db(ref, ref + ruido) == pytest.approx(20 * math.log10(2.0 / 0.2), abs=1e-9)


def test_snr_db_sin_error_es_infinito():
    x = np.arange(10.0)
    assert snr_db(x, x) == math.inf


# ------------------------------------------------------------------ lÃ­nea base y limpieza


def tren_de_pulsos(n, fs, periodo=1.0, ancho=0.01):
    t = np.arange(n) / fs
    fase = (t % periodo) - periodo / 2
    return np.exp(-0.5 * (fase / ancho) ** 2)


def test_mediana_en_cascada_elimina_deriva_de_0_3_hz():
    n = 30 * FS
    t = np.arange(n) / FS
    pulsos = tren_de_pulsos(n, FS)
    deriva = np.sin(2 * np.pi * 0.3 * t)
    base = linea_base_mediana(pulsos + deriva, FS)
    # se excluye 1 s en cada borde: la reflexiÃ³n sesga la mediana donde la deriva tiene
    # pendiente (limpiar lo evita extendiendo la seÃ±al antes de estimar la lÃ­nea base)
    centro = slice(FS, -FS)
    # la lÃ­nea base estimada sigue a la deriva y no contiene los pulsos
    assert np.max(np.abs(base - deriva)[centro]) < 0.1
    resto = pulsos + deriva - base
    assert np.sqrt(np.mean((resto - pulsos)[centro] ** 2)) < 0.05


def mediana_directa(x, ventana):
    """Mediana mÃ³vil calculada ventana por ventana, como referencia."""
    mitad = ventana // 2
    ext = np.pad(x, mitad, mode="reflect")
    return np.array([np.median(ext[i : i + ventana]) for i in range(len(x))])


@pytest.mark.parametrize("bloque", [1, 7, 50, 1000, 10**6])
def test_mediana_por_bloques_coincide_con_la_de_una_vez(bloque):
    x = np.random.default_rng(0).normal(size=237)
    esperado = mediana_directa(x, 21)
    assert np.array_equal(mediana_movil(x, 21, bloque=bloque), esperado)


def test_mediana_movil_rechaza_ventana_par():
    with pytest.raises(ValueError):
        mediana_movil(np.ones(10), 4)


@pytest.mark.parametrize("metodo", ["mediana", "promedio", "fir"])
def test_limpiar_conserva_el_largo_y_quita_la_deriva(metodo):
    n = 40 * FS
    t = np.arange(n) / FS
    deriva = np.sin(2 * np.pi * 0.1 * t)
    y = limpiar(tren_de_pulsos(n, FS) + deriva, FS, metodo)
    assert len(y) == n
    # la deriva queda muy atenuada (los pulsos sin deriva tienen desviaciÃ³n ~0.1)
    centro = slice(5 * FS, -5 * FS)
    assert np.std(y[centro]) < 0.3 * np.std(deriva)


def test_limpiar_quita_la_red_de_50_hz():
    n = 20 * FS
    y = limpiar(ruido_red(n, FS), FS)
    centro = slice(2 * FS, -2 * FS)
    # el tono de 50 Hz y su armÃ³nico quedan 40 dB o mÃ¡s abajo
    assert np.mean(y[centro] ** 2) < 1e-4 * np.mean(ruido_red(n, FS) ** 2)


def test_limpiar_metodo_desconocido():
    with pytest.raises(ValueError):
        limpiar(np.ones(100), FS, "otro")


def test_limpiar_mejora_el_snr_con_ruido_sintetico():
    s, _, bw, ma = ecg_con_ruidos()
    x, _ = contaminar(s, bw, ma, 0, FS)
    assert snr_db(s, limpiar(x, FS)) > snr_db(s, x) + 3


@pytest.mark.parametrize(
    ("df", "fs", "ventana"),
    [(0.5, 360, "hamming"), (2, 360, "hamming"), (4, 360, "hann"), (10, 1000, "rect")],
)
def test_n_coef_requerido_sigue_la_formula_y_es_impar(df, fs, ventana):
    k = {"hamming": 3.3, "hann": 3.1, "rect": 0.9}[ventana]
    n = n_coef_requerido(df, fs, ventana)
    assert n % 2 == 1
    # es el menor impar que alcanza la transiciÃ³n pedida
    assert k * fs / df <= n <= k * fs / df + 2


def test_n_coef_requerido_deriva_de_0_5_hz():
    assert n_coef_requerido(0.5, 360) == 2377


def test_n_coef_requerido_ventana_desconocida():
    with pytest.raises(ValueError):
        n_coef_requerido(1, 360, "blackman")


# ------------------------------------------------------------------ detector


def test_pan_tompkins_detecta_un_latido_en_los_primeros_100_ms():
    x, r = ecg_sintetico(FS, 20)
    # se recorta el inicio para que el primer R caiga a unos 50 ms
    corte = r[0] - round(0.05 * FS)
    x, r = x[corte:], r - corte
    detectados, _ = pan_tompkins(x, FS)
    assert r[0] < 0.1 * FS
    # el latido del borde cuenta como acierto con la tolerancia de 150 ms
    ev = evaluar(detectados, r, FS)
    assert ev["FN"] == 0
    assert np.min(np.abs(detectados - r[0])) <= 0.150 * FS


def test_pan_tompkins_detecta_todos_los_latidos_sin_dobles():
    x, r = ecg_sintetico(FS, 60)
    detectados, etapas = pan_tompkins(x, FS)
    ev = evaluar(detectados, r, FS)
    assert ev["TP"] == len(r)
    assert ev["FP"] == 0
    # el perÃ­odo refractario evita detecciones a menos de 200 ms
    assert np.min(np.diff(detectados)) >= 0.2 * FS
    # las etapas tienen el largo de la seÃ±al
    assert all(len(v) == len(x) for v in etapas.values())


def test_pan_tompkins_con_ruido_a_6_db_y_limpieza():
    s, r, bw, ma = ecg_con_ruidos(duracion=60)
    x, _ = contaminar(s, bw, ma, 6, FS)
    detectados, _ = pan_tompkins(limpiar(x, FS), FS)
    ev = evaluar(detectados, r, FS)
    assert ev["Se"] >= 0.95
    assert ev["VPP"] >= 0.95


def test_pan_tompkins_sin_latidos_devuelve_vacio():
    detectados, _ = pan_tompkins(np.zeros(5 * FS), FS)
    assert len(detectados) == 0


# ------------------------------------------------------------------ evaluaciÃ³n y FC


def test_evaluar_caso_armado_a_mano():
    # fs = 1000 y tol = 0.05 s -> 50 muestras
    detectados = [100, 310, 500, 505, 900]
    referencia = [100, 300, 700, 900]
    ev = evaluar(detectados, referencia, 1000, tol=0.05)
    # aciertos: 100, 310 (a 10 de 300) y 900; falsos positivos: 500 y 505; falso negativo: 700
    assert (ev["TP"], ev["FP"], ev["FN"]) == (3, 2, 1)
    assert ev["Se"] == pytest.approx(3 / 4)
    assert ev["VPP"] == pytest.approx(3 / 5)


def test_evaluar_no_cuenta_dos_veces_una_deteccion():
    # una detecciÃ³n entre dos anotaciones cercanas solo empareja con una
    ev = evaluar([110], [100, 120], 1000, tol=0.05)
    assert (ev["TP"], ev["FP"], ev["FN"]) == (1, 0, 1)


def test_evaluar_no_cuenta_dos_veces_una_anotacion():
    # dos detecciones sobre una anotaciÃ³n: una acierta y la otra es falso positivo
    ev = evaluar([95, 105], [100], 1000, tol=0.05)
    assert (ev["TP"], ev["FP"], ev["FN"]) == (1, 1, 0)


def test_evaluar_tolerancia_en_el_borde():
    # exactamente a 50 muestras todavÃ­a cuenta; a 51 no
    assert evaluar([150], [100], 1000, tol=0.05)["TP"] == 1
    assert evaluar([151], [100], 1000, tol=0.05)["TP"] == 0


def test_evaluar_sin_detecciones_ni_anotaciones():
    ev = evaluar([], [], FS)
    assert (ev["TP"], ev["FP"], ev["FN"]) == (0, 0, 0)
    assert math.isnan(ev["Se"])
    assert math.isnan(ev["VPP"])


def test_evaluar_no_depende_del_orden():
    ev1 = evaluar([900, 100, 300], [300, 100, 900], 1000)
    assert (ev1["TP"], ev1["FP"], ev1["FN"]) == (3, 0, 0)


def test_frecuencia_cardiaca_con_rr_constante():
    rr = 0.8
    r = np.round(np.arange(12) * rr * FS).astype(int)
    t, fc = frecuencia_cardiaca(r, FS)
    assert len(t) == len(fc) == 11
    assert np.allclose(fc, 60 / rr)
    # cada valor se asigna al instante del latido que cierra el intervalo
    assert np.allclose(t, r[1:] / FS)


def test_frecuencia_cardiaca_con_menos_de_dos_latidos():
    t, fc = frecuencia_cardiaca([100], FS)
    assert len(t) == len(fc) == 0


def test_error_fc_medio():
    ref = np.round(np.arange(20) * 0.8 * FS).astype(int)
    assert error_fc_medio(ref, ref, FS) == pytest.approx(0.0)
    # RR de 0.75 s da 80 lpm contra 75 lpm
    det = np.round(np.arange(20) * 0.75 * FS).astype(int)
    assert error_fc_medio(det, ref, FS) == pytest.approx(5.0, abs=0.1)


# ------------------------------------------------------------------ funciones auxiliares


def test_emparejar_devuelve_las_posiciones():
    detectados = [100, 310, 500, 505, 900]
    referencia = [100, 300, 700, 900]
    aciertos, fp, fn = emparejar(detectados, referencia, 1000, tol=0.05)
    assert list(aciertos) == [100, 310, 900]
    assert list(fp) == [500, 505]
    assert list(fn) == [700]


def test_emparejar_con_arreglos_vacios():
    aciertos, fp, fn = emparejar([], [10, 20], FS)
    assert len(aciertos) == len(fp) == 0
    assert list(fn) == [10, 20]


def test_ruido_unitario_tiene_media_cero_y_potencia_uno():
    v = np.random.default_rng(0).normal(3.0, 5.0, size=100)
    for n in (50, 100, 400):
        r = ruido_unitario(v, n)
        assert len(r) == n
        assert np.mean(r) == pytest.approx(0, abs=1e-12)
        assert np.mean(r**2) == pytest.approx(1.0)


@pytest.mark.parametrize("objetivo", [20, 6, -5])
def test_escalar_a_snr(objetivo):
    s, _, bw, _ = ecg_con_ruidos(duracion=10)
    r = escalar_a_snr(s, ruido_unitario(bw, len(s)), objetivo)
    assert snr_db(s, s + r) == pytest.approx(objetivo, abs=1e-9)


@pytest.mark.parametrize("metodo", ["mediana", "promedio", "fir"])
def test_quitar_linea_base_conserva_el_largo_y_quita_un_desfase_lento(metodo):
    n = 40 * FS
    t = np.arange(n) / FS
    deriva = 0.5 * np.sin(2 * np.pi * 0.1 * t)
    pulsos = tren_de_pulsos(n, FS)
    y = quitar_linea_base(pulsos + deriva, FS, metodo)
    assert len(y) == n
    centro = slice(5 * FS, -5 * FS)
    # el error respecto de los pulsos solos es menor que la propia deriva
    assert np.std((y - pulsos)[centro]) < 0.5 * np.std(deriva)


def test_quitar_linea_base_metodo_desconocido():
    with pytest.raises(ValueError):
        quitar_linea_base(np.ones(100), FS, "otro")
