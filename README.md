# Laboratorio 1 · Procesamiento de Señales e Imágenes (13318)

[![CI](https://github.com/Sahid-Nazar/Lab_1_PSI/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahid-Nazar/Lab_1_PSI/actions/workflows/ci.yml)

Del muestreo al filtrado: muestreo, DFT/FFT, convolución, filtros FIR por ventana y un caso aplicado (**Opción A, ECG**: limpieza de un electrocardiograma ruidoso y detección de latidos). Informe en [`informe/lab1.md`](informe/lab1.md) (fuente editable) e `informe/lab1.pdf` (versión entregada).

## Integrantes

| Integrante | Usuario de GitHub | Rol y contribución principal | Rut estudiante |
|---|---|---|---|
| Sahid Nazar | Sahid-Nazar | Coordinación e integración: repositorio, CI, Docker y revisión del informe | 20.879.921-5 |
| Andrés Ordoñez | andresordonez-collab | Muestreo, DFT y FFT (tareas 1 y 2) |  |
| Renato Segura | rsegurapardo-cyber | Convolución y filtros FIR por ventana (tareas 3 y 4) |  |
| Mario Nova | marito1226 | Caso ECG: contaminación, limpieza y medición del SNR |  |
| Lucas Silva | Wibloop | Detector de picos R, evaluación y análisis de resultados | 21.421.235-8 |

## Instalación (sin Docker)

Requiere Python ≥ 3.11.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Pruebas

```bash
pytest -v        # unitarias (tests/lab1/unit) e integración (tests/lab1/integration)
ruff check .
```

Las pruebas no necesitan internet ni datos: usan señales sintéticas y comparan contra propiedades teóricas (picos, simetrías, Parseval, largos) y contra `np.fft`, `np.convolve` y `scipy.signal.freqz` como referencia. Una prueba recorre el código de la parte común y falla si usa `np.fft` o `scipy`. Con los datos descargados se activa además una prueba de lectura de un registro real.

## Ejecución

### Con Docker

```bash
docker compose build
docker compose run --rm tests   # pruebas unitarias y de integración
docker compose run --rm lab1    # descarga los datos y regenera figuras y tablas
```

`lab1` monta `./data`, `./resultados` e `./informe`, de modo que los resultados quedan en el repositorio local. La primera ejecución descarga unos 13 MB de PhysioNet (necesita internet); las siguientes reutilizan `data/`.

### Sin Docker

```bash
psi-lab1                          # todo, con datos reales (unos 3 min)
psi-lab1 --sintetico --sin-informe   # sin descargas, unos 20 s (es lo que corre el CI)
```

| Opción | Efecto |
|---|---|
| `--sintetico` | usa solo señales sintéticas, sin descargar datos |
| `--sin-informe` | no copia las figuras a `informe/figuras` |
| `--salida CARPETA` | carpeta de resultados (por defecto `resultados`) |
| `--datos CARPETA` | carpeta de datos de MIT-BIH (por defecto `data`) |
| `--informe CARPETA` | carpeta del informe (por defecto `informe`) |

Las semillas son fijas. Los tiempos medidos (F2, F6, T3) dependen de la máquina: sus valores cambian levemente entre ejecuciones.

Con datos reales, `psi-lab1` copia las figuras a `informe/figuras`, que es la carpeta que usa `informe/lab1.md`. Con `--sintetico` no se copian, para no reemplazar las figuras del informe. Las cifras de las tablas del informe son las de `resultados/tablas`.

### Qué se genera

Figuras PNG en `resultados/figuras/` y tablas CSV en `resultados/tablas/`:

| Archivo | Contenido | Tarea |
|---|---|---|
| `T1_alias.csv`, `F1_aliasing.png` | alias medido contra predicho; 3 y 13 Hz con las mismas muestras | 1.2, 1.3 |
| `F2_tiempos_dft.png`, `F2_tiempos.csv`, `F2_pendientes.csv` | tiempos de `dft`, `np.fft.fft` y FFT propia, y pendientes log-log | 2.2 |
| `F3_resolucion.png`, `F3_separacion.csv` | tonos de 50 y 52 Hz según T y con relleno de ceros | 2.3, 2.4 |
| `F4_fuga.png`, `F4_fuga.csv` | tono débil de 80 Hz con ventana rectangular y Hann | 2.5 |
| `F5_circular.png`, `F5_circular.csv` | convolución circular contra lineal | 3.2 |
| `F6_tiempos_convolucion.png`, `F6_tiempos.csv`, `F6_cruce.csv` | convolución directa contra FFT y punto de cruce | 3.3 |
| `F7_respuesta_filtros.png`, `T2_filtros.csv` | \|H(f)\| según ventana y coeficientes; transición y atenuación | 4.2 |
| `F8_chirp.png`, `F8_chirp.csv` | chirp de 0 a 500 Hz antes y después del pasabajos | 4.3 |
| `F9_espectros_ecg.png` | espectros del ECG, de cada ruido y de la mezcla | A.2 |
| `F10_linea_base.png`, `T3_linea_base.csv` | deriva: FIR de 0,5 Hz, mediana y promedio móvil | A.3 |
| `T6_red.csv` | ganancia del pasabajos de 40 Hz, del rechazabanda y de la cadena | A.3 |
| `T4_snr.csv` | SNR antes y después de limpiar, SNR del ruido residual y techo del registro | A.1, A.3 |
| `F11_pan_tompkins.png` | etapas del detector de picos R | A.4 |
| `T5_deteccion.csv`, `F12_fallas.png`, `F12_errores.csv` | sensibilidad, VPP y tramos de falla (incluye 105 y 108) | A.5 |
| `F13_frecuencia_cardiaca.png`, `F13_fc.csv` | frecuencia cardíaca detectada contra anotada | A.6 |

## Interfaz pública

Todos los módulos están en `psi_lab.lab1`. Los argumentos de señal son arreglos 1D de NumPy (o listas); las frecuencias están en Hz y los tiempos en segundos. Los errores de uso lanzan `ValueError`.

```python
import numpy as np
from psi_lab.lab1.muestreo import muestrear, frecuencia_alias
from psi_lab.lab1.dft import espectro
from psi_lab.lab1.filtros import fir_pasabajos, filtrar

# 13 Hz muestreados a 10 Hz se ven como 3 Hz
t, x = muestrear(lambda t: np.cos(2 * np.pi * 13 * t), fs=10, duracion=10)
freqs, amp = espectro(x, fs=10)
print(frecuencia_alias(13, 10), freqs[np.argmax(amp)])   # 3.0 3.0

# pasabajos de 100 Hz con 101 coeficientes; la salida tiene el largo de la entrada
h = fir_pasabajos(fc=100, fs=1000, n_coef=101)
y = filtrar(np.random.default_rng(0).normal(size=500), h)
print(len(h), len(y))                                     # 101 500
```

### `muestreo`

```python
muestrear(fun, fs, duracion) -> (t, x)
```
Evalúa `fun(t)` en `t = n / fs`, `n = 0..N-1`, con `N = round(fs * duracion)`. `fun` recibe el arreglo `t` completo y retorna un arreglo del mismo largo. `fs` en Hz, `duracion` en s. Retorna `t` (s) y `x` (`float`), ambos de largo `N`.

```python
frecuencia_alias(f, fs) -> float | ndarray
```
Frecuencia aparente en `[0, fs/2]` de una senoidal de `f` Hz muestreada a `fs` Hz: `r = |f| mod fs`, y `fs - r` si `r > fs/2`. Acepta escalares (retorna `float`) y arreglos (retorna arreglo de la misma forma).

### `dft`

```python
dft(x) -> ndarray complejo
idft(X) -> ndarray complejo
```
DFT y DFT inversa por definición, O(N²), con `X[k] = Σ x[n] exp(-2j·π·k·n / N)`. Entrada 1D no vacía, real o compleja; salida compleja de largo `N`. `idft` retorna complejo (la parte imaginaria es solo error numérico para una `X` de señal real).

```python
ventana(n, tipo) -> ndarray
```
Ventana simétrica de `n` puntos (denominador `n - 1`). `tipo` ∈ {`"rect"`/`"rectangular"`, `"hann"`, `"hamming"`}, sin distinguir mayúsculas; otro nombre lanza `ValueError`.

```python
espectro(x, fs, ventana="rect", nfft=None) -> (freqs, amp)
```
Espectro de amplitud de un lado de la señal real `x`. Multiplica por la ventana, calcula la FFT de largo `nfft` y toma `k = 0..nfft//2`. `nfft` por defecto es `len(x)`; si es mayor se rellena con ceros, si es menor se usa `x[:nfft]`. `freqs = k·fs/nfft` (Hz) y `amp = |X| / Σw`, duplicada salvo en DC y Nyquist (si `nfft` es par), de modo que un tono de amplitud `A` aparece con amplitud `A` con cualquier ventana. Ambos retornos tienen largo `nfft//2 + 1`.

### `convolucion`

```python
convolucion_directa(x, h) -> ndarray
convolucion_fft(x, h) -> ndarray
convolucion_circular(x, h, n=None) -> ndarray
```
`convolucion_directa` y `convolucion_fft` retornan la convolución lineal completa, de largo `len(x) + len(h) - 1` (real si ambas entradas son reales). La primera es por definición, O(N·M); la segunda rellena con ceros hasta una potencia de 2 y usa el teorema de la convolución. `convolucion_circular` calcula el producto en frecuencia sin relleno adicional: retorna largo `n` (por defecto `max(len(x), len(h))`; un `n` menor lanza `ValueError`), igual a la lineal con las muestras de índice `≥ n` plegadas módulo `n`.

### `filtros`

```python
fir_pasabajos(fc, fs, n_coef, ventana="hamming") -> h
fir_pasaaltos(fc, fs, n_coef, ventana="hamming") -> h
fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming") -> h
fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming") -> h
```
Filtros FIR de fase lineal, de largo `n_coef` (`h` es un arreglo `float` simétrico). Las frecuencias deben cumplir `0 < f < fs/2` (y `f1 < f2`). El pasabajos es una sinc truncada y enventanada, normalizada a ganancia 1 en DC. El pasaaltos sale por inversión espectral (`δ[n-M] - h_lp`), el pasabanda es `lp(f2) - lp(f1)` y el rechazabanda es `lp(f1) + hp(f2)`.

> **`n_coef` par.** El pasaaltos y el rechazabanda lanzan `ValueError` si `n_coef` es par: un FIR simétrico de largo par tiene un cero obligado en `fs/2`, así que no puede ser pasaaltos, y cambiar el largo a escondidas rompería `len(h) == n_coef`. En el pasabajos y el pasabanda se acepta cualquier `n_coef` y `len(h) == n_coef`.

```python
respuesta_frecuencia(h, fs, n=4096) -> (freqs, H)
```
Respuesta en frecuencia de `h` en `n` puntos, con la misma grilla que `scipy.signal.freqz(h, worN=n, fs=fs)`: `freqs = k·fs/(2n)` (Hz), `k = 0..n-1`. `H` es complejo. Si `len(h) > 2n`, `h` se pliega antes de la FFT (el resultado es exacto).

```python
filtrar(x, h) -> ndarray
```
Aplica `h` a `x` por convolución con FFT y compensa el retardo `(len(h) - 1) // 2`: retorna un arreglo del **mismo largo que `x`**, sin desplazar los eventos. Con `len(h)` par el retardo no es entero y se redondea hacia abajo.

### `datos` (caso ECG)

```python
descargar_datos(ruta="data") -> None
leer_registro(nombre, ruta="data") -> (x, fs, latidos)
leer_ruido(nombre, ruta="data") -> ndarray
ecg_sintetico(fs=360, duracion=60, fc_lpm=70, variabilidad=0.05, semilla=0) -> (x, r_muestras)
ruidos_sinteticos(n, fs, semilla=0) -> (bw, ma)
```
`descargar_datos` baja de PhysioNet, una sola vez, los registros 100, 101, 103, 105 y 108 de MIT-BIH y `bw` y `ma` de la base de ruido NST. `leer_registro` retorna el canal 0 (MLII) en mV, `fs` en Hz y los índices de muestra de los latidos anotados (solo símbolos de latido). `ecg_sintetico` genera un ECG como suma de gaussianas (ondas P, Q, R, S, T) con RR variable y retorna también los índices de los picos R. `ruidos_sinteticos` entrega una deriva (senoidales bajo 0,5 Hz) y un ruido muscular de banda ancha (desviación estándar 1).

### `caso_ecg`

```python
contaminar(s, bw, ma, snr_db, fs) -> (x, r)
snr_db(ref, y) -> float
ruido_red(n, fs, f_red=50) -> ndarray
```
`contaminar` suma a `s` (mV) la deriva `bw`, el ruido muscular `ma` (se recortan o repiten al largo de `s`) y la red (tono de `f_red` Hz más su tercer armónico con amplitud 1/3), cada uno con media cero y potencia unitaria, escalados para que el SNR respecto de la potencia de `s` sin su media sea `snr_db`. Retorna `x = s + r` y el ruido `r`. `snr_db(ref, y) = 10·log10(P(ref) / P(y - ref))`.

```python
limpiar(x, fs, metodo_base="promedio") -> ndarray
quitar_linea_base(x, fs, metodo="promedio") -> ndarray
n_coef_requerido(df, fs, ventana="hamming") -> int
```
`limpiar` quita deriva, red y ruido muscular: línea base, rechazabanda de 48 a 52 Hz y pasabajos de 40 Hz, con la señal extendida por reflexión para evitar el transitorio de borde. `metodo_base` ∈ {`"promedio"` (promedio móvil de 1 s, por defecto: mejor SNR y menor distorsión del QRS en la tabla T3), `"mediana"` (medianas en cascada de 200 y 600 ms), `"fir"` (pasaaltos de 0,5 Hz)}. Retorna la señal limpia, del largo de `x`. `n_coef_requerido` da el número impar de coeficientes para un ancho de transición `df` (Hz): `N ≈ k·fs/df` con `k` = 0,9 (rect), 3,1 (hann) o 3,3 (hamming).

```python
pan_tompkins(x, fs) -> (r_muestras, etapas)
```
Detector de picos R: pasabanda de 5 a 15 Hz, derivada, cuadrado, promedio móvil de 150 ms y umbral adaptativo con período refractario de 200 ms. Retorna los índices de muestra de los picos R (arreglo de `int`) y un diccionario `etapas` con las señales `"pasabanda"`, `"derivada"`, `"cuadrado"` e `"integrada"`, cada una del largo de `x`.

```python
evaluar(detectados, referencia, fs, tol=0.150) -> dict
frecuencia_cardiaca(r_muestras, fs) -> (t, fc_lpm)
```
`evaluar` empareja detecciones y anotaciones **uno a uno** con tolerancia `tol` (s) y retorna un diccionario con `TP`, `FP`, `FN`, `Se = TP/(TP+FN)` y `VPP = TP/(TP+FP)` (`nan` si el denominador es 0). `frecuencia_cardiaca` retorna `FC = 60/RR` (lpm) en el instante de cada latido desde el segundo.

## Datos

Se usan MIT-BIH Arrhythmia Database (registros 100, 101 y 103 limpios; 105 y 108 difíciles) y MIT-BIH Noise Stress Test Database (`bw` y `ma`), ambas de [PhysioNet](https://physionet.org/content/mitdb/) a 360 Hz y leídas con `wfdb`. **No se versionan**: `data/` y `resultados/` están en `.gitignore`. Se descargan al ejecutar `psi-lab1` (o con `descargar_datos()`); el CI y las pruebas trabajan solo con señales sintéticas.

## Estructura

```text
src/psi_lab/lab1/
  _fft.py               FFT propia (radix-2 y Bluestein), solo NumPy
  muestreo.py           muestreo y aliasing                  } parte común:
  dft.py                DFT, ventanas y espectro             } solo NumPy,
  convolucion.py        convolución directa, FFT y circular  } sin np.fft ni scipy
  filtros.py            filtros FIR por ventana              }
  datos.py              descarga y lectura de MIT-BIH, señales sintéticas
  caso_ecg.py           limpieza, detector de picos R y métricas
  generar_resultados.py comando psi-lab1: figuras y tablas
tests/lab1/
  unit/                 una función a la vez, contra propiedades teóricas
  integration/          flujo completo del caso ECG y del comando psi-lab1
informe/                informe (lab1.md, lab1.pdf y figuras/)
data/                   datos descargados (no versionados)
resultados/             figuras y tablas generadas (no versionadas)
```

## Flujo de trabajo y CI

Cada parte se desarrolló en su propia rama y se integró a `main` por pull request. `main` está protegida: exige PR y que pasen los cinco checks del CI (`lint`, `test` en Python 3.11, 3.12 y 3.13, y `docker`), que también se ejecuta en las etiquetas (`lab*`, `v*`). El job `docker` construye la imagen, corre las pruebas y ejecuta `lab1 --sintetico --sin-informe`.
