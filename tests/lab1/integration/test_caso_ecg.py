"""Flujo completo del caso ECG con señales sintéticas (sin descargar datos)."""

from psi_lab.lab1.caso_ecg import (
    contaminar,
    error_fc_medio,
    evaluar,
    limpiar,
    pan_tompkins,
    snr_db,
)
from psi_lab.lab1.datos import ecg_sintetico, ruidos_sinteticos

FS = 360


def test_flujo_completo_a_6_db():
    # ECG sintético sin media como referencia del SNR
    s, r_ref = ecg_sintetico(FS, 60, semilla=0)
    s_ref = s - s.mean()
    bw, ma = ruidos_sinteticos(len(s_ref), FS, semilla=1)

    # contaminación a 6 dB y limpieza
    x, _ = contaminar(s_ref, bw, ma, 6, FS)
    y = limpiar(x, FS)
    snr_antes, snr_despues = snr_db(s_ref, x), snr_db(s_ref, y)

    # detección y evaluación contra los picos R conocidos
    detectados, _ = pan_tompkins(y, FS)
    ev = evaluar(detectados, r_ref, FS)

    assert snr_despues > snr_antes
    assert ev["Se"] >= 0.95
    assert ev["VPP"] >= 0.95
    assert error_fc_medio(detectados, r_ref, FS) < 2
