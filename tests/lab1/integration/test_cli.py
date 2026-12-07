"""Flujo completo del comando psi-lab1 con señales sintéticas (sin descargar datos).

No se prueban tiempos de ejecución: las tablas de tiempos solo se revisan en su forma.
"""

import csv
import math

import pytest

from psi_lab.lab1.generar_resultados import main

FIGURAS = [
    "F1_aliasing", "F2_tiempos_dft", "F3_resolucion", "F4_fuga", "F5_circular",
    "F6_tiempos_convolucion", "F7_respuesta_filtros", "F8_chirp", "F9_espectros_ecg",
    "F10_linea_base", "F11_pan_tompkins", "F12_fallas", "F13_frecuencia_cardiaca",
]
TABLAS = [
    "T1_alias", "F2_tiempos", "F2_pendientes", "F3_separacion", "F4_fuga", "F5_circular",
    "F6_tiempos", "F6_cruce", "T2_filtros", "F8_chirp", "T3_linea_base", "T4_snr",
    "T5_deteccion", "T6_red", "F12_errores", "F13_fc",
]


def leer(ruta):
    """Filas de un CSV como diccionarios, con los números convertidos a float."""
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for fila in filas:
        for clave, valor in fila.items():
            try:
                fila[clave] = float(valor)
            except ValueError:
                pass
    return filas


@pytest.fixture(scope="module")
def resultados(tmp_path_factory):
    """Corre una vez todo el comando, incluida la compilación de un informe mínimo."""
    raiz = tmp_path_factory.mktemp("repo")
    (raiz / "informe").mkdir()
    # informe mínimo que lee una figura generada desde la raíz
    (raiz / "informe" / "lab1.typ").write_text(
        '= Prueba\n#image("/resultados/figuras/F1_aliasing.png", width: 50%)\n',
        encoding="utf-8",
    )
    codigo = main([
        "--sintetico",
        "--salida", str(raiz / "resultados"),
        "--informe", str(raiz / "informe" / "lab1.typ"),
    ])
    assert codigo == 0
    return raiz


def tabla(resultados, nombre):
    return leer(resultados / "resultados" / "tablas" / f"{nombre}.csv")


def test_se_generan_todas_las_figuras_y_tablas(resultados):
    for nombre in FIGURAS:
        ruta = resultados / "resultados" / "figuras" / f"{nombre}.png"
        assert ruta.is_file()
        # firma de un archivo PNG
        assert ruta.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for nombre in TABLAS:
        assert (resultados / "resultados" / "tablas" / f"{nombre}.csv").is_file()


def test_informe_se_compila_con_la_figura(resultados):
    pdf = resultados / "informe" / "lab1.pdf"
    assert pdf.read_bytes()[:5] == b"%PDF-"


def test_alias_medido_coincide_con_el_predicho(resultados):
    filas = tabla(resultados, "T1_alias")
    assert [f["f_hz"] for f in filas] == [3, 7, 13, 23]
    for f in filas:
        assert f["alias_predicho_hz"] == 3
        assert f["alias_medido_hz"] == pytest.approx(3.0)


def test_forma_de_las_tablas_de_tiempos(resultados):
    # solo la forma: los valores dependen de la máquina
    pendientes = tabla(resultados, "F2_pendientes")
    assert [p["metodo"] for p in pendientes] == ["dft", "np.fft.fft", "fft propia"]
    assert all(math.isfinite(p["pendiente_log_log"]) for p in pendientes)
    tiempos = tabla(resultados, "F2_tiempos")
    assert tiempos[0]["N"] == 16
    assert tiempos[-1]["N"] == 2**20
    # la DFT por definición solo se mide hasta 2^12
    assert all(math.isnan(t["t_dft_s"]) for t in tiempos if t["N"] > 2**12)
    assert all(t["t_dft_s"] > 0 for t in tiempos if t["N"] <= 2**12)
    assert all(t["t_directa_s"] > 0 and t["t_fft_s"] > 0 for t in tabla(resultados, "F6_tiempos"))


def test_resolucion_de_dos_tonos(resultados):
    filas = tabla(resultados, "F3_separacion")
    por_caso = {(f["T_s"], f["nfft"] / f["N"]): f for f in filas}
    # con T = 0.25 s (resolución 4 Hz) los tonos de 50 y 52 Hz no se separan
    assert por_caso[(0.25, 1)]["valle_en_51hz_db"] > -3
    # desde T = 0.5 s (resolución 2 Hz = separación) hay un valle profundo
    for dur in (0.5, 1.0, 2.0):
        assert por_caso[(dur, 1)]["valle_en_51hz_db"] < -20
    # el relleno con ceros no cambia la resolución real
    assert por_caso[(0.25, 8)]["valle_en_51hz_db"] == pytest.approx(
        por_caso[(0.25, 1)]["valle_en_51hz_db"]
    )


def test_fuga_con_ventanas(resultados):
    filas = {f["ventana"]: f for f in tabla(resultados, "F4_fuga")}
    # con rectangular el tono débil queda bajo la fuga del fuerte; con Hann se ve
    assert filas["rect"]["tono_visible"] == 0
    assert filas["hann"]["tono_visible"] == 1
    assert filas["hann"]["nivel_en_80hz_con_tono_db"] == pytest.approx(-60, abs=1)


def test_convolucion_circular_difiere_solo_en_el_solapamiento(resultados):
    filas = tabla(resultados, "F5_circular")
    # M = 5: solapan las M - 1 = 4 primeras muestras
    for fila in filas:
        if fila["n"] < 4:
            assert abs(fila["diferencia_con_lineal"]) > 1e-3
        else:
            assert fila["diferencia_con_lineal"] == pytest.approx(0, abs=1e-9)
        # la circular es la lineal plegada
        assert fila["circular_sin_relleno"] == pytest.approx(fila["lineal_plegada"], abs=1e-9)


def test_filtros_cumplen_la_atenuacion_de_cada_ventana(resultados):
    filas = tabla(resultados, "T2_filtros")
    assert len(filas) == 12
    for f in filas:
        if f["n_coef"] >= 51:
            assert f["atenuacion_medida_db"] == pytest.approx(f["atenuacion_teorica_db"], abs=3)
            assert 0.6 < f["ancho_medido_hz"] / f["ancho_teorico_hz"] < 1.4
    # más coeficientes, transición más angosta
    for ventana in ("rect", "hamming", "hann"):
        anchos = [f["ancho_medido_hz"] for f in filas if f["ventana"] == ventana]
        assert anchos == sorted(anchos, reverse=True)


def test_ganancia_del_chirp_sigue_a_la_teorica(resultados):
    for f in tabla(resultados, "F8_chirp"):
        assert f["ganancia_medida"] == pytest.approx(f["ganancia_teorica"], rel=0.1)


def test_limpieza_mejora_el_snr_en_6_y_0_db(resultados):
    filas = tabla(resultados, "T4_snr")
    assert {f["snr_objetivo_db"] for f in filas} == {12, 6, 0}
    for f in filas:
        assert f["snr_antes_db"] == pytest.approx(f["snr_objetivo_db"], abs=0.01)
        if f["snr_objetivo_db"] <= 6:
            assert f["snr_despues_db"] > f["snr_antes_db"]
        # el ruido que queda tras limpiar es menor que el agregado, en todos los niveles
        assert f["snr_ruido_residual_db"] > f["snr_antes_db"] + 6
        # el techo es positivo: la cadena casi no cambia la señal limpia
        assert f["techo_snr_db"] > 0


def test_deteccion_en_registros_limpios(resultados):
    filas = tabla(resultados, "T5_deteccion")
    limpios = [f for f in filas if str(f["registro"]).startswith("sint") and "dificil" not in f["registro"]]
    assert len(limpios) == 12
    for f in limpios:
        assert f["Se"] >= 0.95
        assert f["VPP"] >= 0.95
        assert f["error_fc_medio_lpm"] < 2
    # los registros difíciles también aparecen
    assert {f["registro"] for f in filas if "dificil" in f["registro"]} == {
        "sint_dificil1", "sint_dificil2"
    }


def test_comparacion_de_linea_base(resultados):
    filas = {f["metodo"]: f for f in tabla(resultados, "T3_linea_base")}
    assert set(filas) == {"mediana", "promedio", "fir"}
    # todos dejan menos de la mitad de la potencia de deriva bajo 0.5 Hz
    for f in filas.values():
        assert f["potencia_residual_bajo_0_5hz_pct"] < 50


def test_ganancia_de_la_cadena_en_frecuencias_clave(resultados):
    filas = {f["frecuencia_hz"]: f for f in tabla(resultados, "T6_red")}
    # la banda del QRS pasa sin cambio
    for f in (5, 15, 25):
        assert abs(filas[f]["cadena_db"]) < 0.1
    # en la frecuencia de corte un FIR por ventana tiene -6 dB
    assert filas[40]["pasabajos_40hz_db"] == pytest.approx(-6.02, abs=0.1)
    # red, interferencia de 60 Hz y armónico de 150 Hz quedan muy atenuados
    for f in (50, 60, 150):
        assert filas[f]["cadena_db"] < -60
    # el pasabajos solo ya atenúa los 50 Hz por más de 40 dB
    assert filas[50]["pasabajos_40hz_db"] < -40
    assert filas[50]["cadena_db"] == pytest.approx(
        filas[50]["pasabajos_40hz_db"] + filas[50]["rechazabanda_48_52hz_db"], abs=0.01
    )