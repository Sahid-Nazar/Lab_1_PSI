# Laboratorio 1 · Del muestreo al filtrado

**Procesamiento de Señales e Imágenes (13318) · 2-2026 · Opción A: ECG**

| Integrante | RUT | Usuario de GitHub | Rol y contribución principal |
|---|---|---|---|
| Sahid Nazar | por completar | Sahid-Nazar | Coordinación e integración: repositorio, CI, Docker y revisión del informe |
| Andrés Ordoñez | por completar | andresordonez-collab | Muestreo, DFT y FFT (tareas 1 y 2) |
| Renato Segura | por completar | rsegurapardo-cyber | Convolución y filtros FIR por ventana (tareas 3 y 4) |
| Mario Nova | por completar | marito1226 | Caso ECG: contaminación, limpieza y medición del SNR |
| Lucas Silva | por completar | Wibloop | Detector de picos R, evaluación y análisis de resultados |

## 1. Objetivo y alcance

Se construyen desde cero, usando solo NumPy, las herramientas de las unidades 1 y 2 (muestreo, DFT y FFT, convolución y filtros FIR por ventana), se validan con señales cuyo resultado se conoce por teoría y se aplican al caso A: limpiar electrocardiogramas de MIT-BIH contaminados con deriva de línea base, ruido muscular y red eléctrica, y detectar cada latido para estimar la frecuencia cardíaca. Cada parámetro se justifica con un argumento espectral o con un experimento. Las figuras y tablas las produce el comando `psi-lab1` (`docker compose run --rm lab1`) y se guardan en `resultados/figuras` (F1 a F13) y `resultados/tablas`; las figuras se copian además a `informe/figuras`, y los valores de las tablas de este informe son los de esos archivos.

**Bibliotecas.** La parte común usa solo NumPy, sin `np.fft` ni `scipy`; una prueba recorre el código y lo verifica. En el caso ECG `wfdb` se usa solo para leer los registros. `np.fft` aparece únicamente en la medida de tiempos de la Figura 2 y en la potencia bajo 0,5 Hz de la Tabla 3. `scipy.signal` se usa solo en las pruebas, como referencia.

**Notación.** fs es la frecuencia de muestreo, fc la frecuencia de corte, N el número de muestras o de coeficientes, T la duración de la ventana y Δf un ancho de banda o una resolución en frecuencia.

## 2. Parte común

### 2.1 Muestreo y aliasing

Al muestrear x(t) = cos(2πft) cada 1/fs se obtiene x[n] = cos(2πfn/fs). Como n es entero, sumar a f un múltiplo de fs no cambia las muestras, porque cos(2π(f + k·fs)n/fs) = cos(2πfn/fs + 2πkn), y como el coseno es par, f y −f tampoco se distinguen. Basta entonces reducir f módulo fs y reflejar lo que supera fs/2:

```
r  = |f| mod fs
fa = r          si r ≤ fs/2
fa = fs − r     si r > fs/2                                    (1)
```

La Tabla 1 muestra que {3, 7, 13, 23} Hz con fs = 10 Hz se ven todas como 3 Hz. La frecuencia medida es el pico del espectro de 10 s de señal (resolución de 0,1 Hz) y coincide con la predicha. La Figura 1 muestra dos de ellas, 3 y 13 Hz, con exactamente las mismas muestras. Una prueba adicional comprueba, para 50 pares (f, fs) aleatorios con semilla fija, que el pico del espectro cae a menos de una resolución fs/N de la frecuencia predicha.

**Tabla 1.** Frecuencia aparente [Hz] con fs = 10 Hz.

| f [Hz] | predicha | medida | error |
|:-:|:-:|:-:|:-:|
| 3 | 3,0 | 3,0 | 0,0 |
| 7 | 3,0 | 3,0 | 0,0 |
| 13 | 3,0 | 3,0 | 0,0 |
| 23 | 3,0 | 3,0 | 0,0 |

![](figuras/F1_aliasing.png)

**Figura 1.** Dos senoidales distintas con las mismas muestras.

### 2.2 DFT, resolución y fuga espectral

La DFT y su inversa son

```
X[k] = Σ (n = 0 … N−1)  x[n] · e^(−j2πkn/N)
x[n] = (1/N) · Σ (k = 0 … N−1)  X[k] · e^(j2πkn/N)            (2)
```

`dft` e `idft` evalúan la definición, O(N²), por bloques de filas de la matriz de Fourier para no guardar la matriz completa (con N = 4096 pesaría unos 270 MB). Para el espectro y las demás herramientas se escribió una FFT propia: radix-2 iterativa y vectorizada (inversión de bits y log₂N etapas de mariposa) cuando N es potencia de 2, y el algoritmo de Bluestein [4] para cualquier otro largo. Este escribe kn = (k² + n² − (k − n)²)/2, con lo que la DFT es una convolución con un chirp que se calcula con la FFT radix-2:

```
X[k] = e^(−jπk²/N) · Σ (n = 0 … N−1)  ( x[n] · e^(−jπn²/N) ) · e^(jπ(k−n)²/N)     (3)
```

El chirp se calcula con k² mod 2N en enteros antes de multiplicar por π/N, para no perder precisión con N grande. `espectro` multiplica por la ventana, calcula la FFT, toma k = 0 … N/2 (parte entera) y divide por la suma de la ventana (duplicando salvo en DC y Nyquist), de modo que un tono de amplitud A aparece con amplitud A con cualquier ventana. Las pruebas comparan contra `np.fft.fft` con tolerancia 10⁻⁹ (incluido N = 100 003), verifican x = idft(dft(x)), la simetría X[N−k] = X[k]* para x real y Parseval.

**Costo.** La Figura 2 mide el tiempo de cada rutina (cada punto se repite hasta acumular al menos 20 ms y se toma el mínimo). La pendiente ajustada para la DFT en N ≥ 2⁷ es 1,85, cercana a 2: corresponde a O(N²). Para las FFT el ajuste se hace solo con N ≥ 2¹⁶, porque con N pequeño domina el costo fijo de cada llamada y la curva es casi plana. Ahí la pendiente es 1,54 (NumPy) y 1,41 (propia), mayor que la de N·log N (cerca de 1,07 en ese rango). El exceso viene de los dos últimos puntos: de N = 2¹⁸ a 2¹⁹ el tiempo de `np.fft.fft` crece 5,7 veces, cuando duplicar N debería costar algo más del doble. Lo más probable es que desde ese tamaño (8 MB por arreglo) los datos ya no quepan en la memoria caché del procesador. Entre 2¹⁰ y 2¹⁸ la pendiente de NumPy es 1,03, la que corresponde a O(N log N). Esta medida depende de la máquina y de su carga: en otra ejecución el mismo ajuste dio 1,10 y 1,16. La FFT propia es entre 6 y 17 veces más lenta que la de NumPy según N, pero crece igual. En N = 2¹² la DFT demora unos 0,7 s y la FFT menos de 1 ms.

![](figuras/F2_tiempos_dft.png)

**Figura 2.** Tiempo de `dft`, de `np.fft.fft` y de la FFT propia.

**Resolución.** Una ventana de duración T resuelve frecuencias separadas por Δf = 1/T. Con tonos de 50 y 52 Hz (fs = 1000 Hz), la Figura 3 dibuja los bins de la DFT (puntos) sobre el espectro interpolado con 16N puntos (línea gris), que aproxima la transformada continua. Desde T = 0,5 s, cuando 1/T = 2 Hz iguala la separación, la transformada ya tiene un valle en 51 Hz (−36,8 dB; su profundidad depende de la fase relativa de los tonos, aquí en fase). Pero la DFT sin relleno solo tiene bins en 50 y 52 Hz, así que se ve una meseta: el valle cae entre dos bins. Desde T = 1 s (Δf = 1 Hz) hay un bin en 51 Hz, que vale cero, y los dos picos se separan también en la DFT. Con T = 0,25 s (Δf = 4 Hz) los tonos forman un solo pico, sin valle (0,7 dB). El relleno con ceros hasta 8N no ayuda: evalúa la misma transformada en una grilla más fina, así que el pico se ve más suave pero el valle sigue en 0,7 dB. Mejora la apariencia, no la resolución, que la fija T.

![](figuras/F3_resolucion.png)

**Figura 3.** Tonos de 50 y 52 Hz según T, y con nfft = 8N: bins de la DFT y espectro interpolado.

**Fuga.** Un tono de 50 Hz de amplitud 1 y otro de 80 Hz de amplitud 10⁻³ (−60 dB), con fs = 1000 Hz y N = 1024 (51,2 ciclos, de modo que hay fuga), se comparan con ventana rectangular y de Hann en la Figura 4. Con la rectangular los lóbulos laterales decaen lento y la fuga del tono fuerte en 80 Hz es de −45 dB, mayor que el tono débil (−60 dB): queda enterrado (la diferencia entre el espectro con y sin el tono débil es de 0,05 dB). Con Hann la fuga baja a −102 dB y el tono se distingue con 42 dB de margen. El costo es un lóbulo principal el doble de ancho (menor resolución): la ventana se elige por rango dinámico o por resolución, según el problema.

![](figuras/F4_fuga.png)

**Figura 4.** Tono débil de −60 dB junto a uno fuerte: rectangular y Hann.

### 2.3 Convolución

La convolución lineal de x (largo N) con h (largo M) tiene largo N + M − 1 y cuesta O(N·M):

```
y[n] = Σ (k)  x[k] · h[n − k]      ⇔      Y = X · H                (4)
```

`convolucion_directa` suma copias desplazadas y escaladas del arreglo más largo. `convolucion_fft` rellena con ceros hasta una potencia de 2, L ≥ N + M − 1, multiplica las FFT y vuelve al tiempo. Sin ese relleno, con L < N + M − 1, el producto de DFT calcula una convolución **circular**: las muestras del resultado lineal con índice ≥ L se pliegan sobre el inicio,

```
yc[n] = Σ (m)  y[n + m·L]                                          (5)
```

La Figura 5 lo muestra con x de 16 muestras y h de 5: solo las primeras M − 1 = 4 muestras difieren, que es donde cae la cola plegada, y el resto coincide con la lineal. Las pruebas verifican coincidencia con `np.convolve` (incluidos largos 1), el desplazamiento por un impulso, la conmutatividad y que la circular es la lineal plegada.

![](figuras/F5_circular.png)

**Figura 5.** Convolución lineal y circular sin relleno.

La Figura 6 compara los tiempos para una señal de 8192 muestras. La directa crece linealmente con el largo del filtro M y la FFT casi no depende de M (su costo lo fija L = 16 384). Con esta implementación la FFT conviene desde M ≈ 943 coeficientes. El cruce depende de la implementación (la directa es una suma vectorizada por coeficiente, mucho más rápida que un doble bucle en Python) y de la máquina, por lo que sirve como orden de magnitud, no como valor universal.

![](figuras/F6_tiempos_convolucion.png)

**Figura 6.** Tiempo de la convolución directa y por FFT según el largo del filtro.

### 2.4 Filtros FIR por ventana

El pasabajos ideal de corte fc tiene respuesta al impulso (2fc/fs)·sinc(2fc(n − M)/fs), infinita. Se trunca a N coeficientes, con retardo M = (N − 1)/2, se multiplica por una ventana w[n] y se normaliza para que la suma de h sea 1 (ganancia 1 en DC):

```
h_pb[n]      = (2fc/fs) · sinc( 2fc·(n − M)/fs ) · w[n]
w_Hann[n]    = 0,5  − 0,5  · cos( 2πn/(N − 1) )
w_Hamming[n] = 0,54 − 0,46 · cos( 2πn/(N − 1) )                    (6)
```

Los demás filtros salen del pasabajos sin diseñar nada nuevo. La inversión espectral h_pa = δ[n − M] − h_pb da el pasaaltos; el pasabanda es h_pb(f2) − h_pb(f1), y el rechazabanda es h_pb(f1) + h_pa(f2) = δ[n − M] − h_bp. Un FIR simétrico de largo par tiene un cero obligado en fs/2, así que no puede ser pasaaltos ni rechazabanda: con N par esos dos filtros lanzan `ValueError` (igual que `scipy.signal.firwin`), en lugar de cambiar el largo en silencio. `filtrar` aplica h por FFT y descarta las primeras (N − 1)/2 muestras, de modo que la salida no se desplaza.

En la Figura 7 y la Tabla 2 se barren N ∈ {21, 51, 101, 201} y las ventanas rectangular, Hamming y Hann para fc = 100 Hz y fs = 1000 Hz. La banda de transición se mide desde que |H| baja de −1 dB hasta el primer mínimo local bajo −15 dB después de fc, y la atenuación es el máximo de |H| más allá de ese mínimo. La atenuación depende solo de la ventana y no de N: unos 21 dB con la rectangular (el rizado de Gibbs no mejora al agregar coeficientes), 44 dB con Hann y 53 dB con Hamming, como predice la teoría [5]. El ancho de transición sí es proporcional a 1/N, con constantes teóricas 0,9·fs/N, 3,1·fs/N y 3,3·fs/N para rectangular, Hann y Hamming; lo medido queda entre 0,79 y 1,25 veces lo teórico, porque la medición va de −1 dB al primer nulo y no abarca toda la transición. Estas constantes son las que se usan después para elegir el orden: N ≈ 3,3·fs/Δf con Hamming.

![](figuras/F7_respuesta_filtros.png)

**Figura 7.** |H(f)| del pasabajos de 100 Hz según ventana y número de coeficientes.

**Tabla 2.** Banda de transición y atenuación del pasabajos de 100 Hz, medidas y teóricas.

| ventana | N | ancho medido [Hz] | ancho teórico [Hz] | atenuación medida [dB] | atenuación teórica [dB] | f a −1 dB [Hz] |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| rect | 21 | 48,1 | 42,9 | 21,9 | 21 | 83,1 |
| rect | 51 | 22,1 | 17,6 | 22,1 | 21 | 90,3 |
| rect | 101 | 10,3 | 8,9 | 21,2 | 21 | 95,9 |
| rect | 201 | 5,1 | 4,5 | 21,1 | 21 | 97,9 |
| hamming | 21 | 130,5 | 157,1 | 51,1 | 53 | 55,5 |
| hamming | 51 | 52,1 | 64,7 | 52,1 | 53 | 82,4 |
| hamming | 101 | 26,0 | 32,7 | 52,9 | 53 | 91,3 |
| hamming | 201 | 12,9 | 16,4 | 53,5 | 53 | 95,7 |
| hann | 21 | 133,2 | 147,6 | 44,4 | 44 | 50,7 |
| hann | 51 | 52,1 | 60,8 | 44,0 | 44 | 81,3 |
| hann | 101 | 26,0 | 30,7 | 43,9 | 44 | 90,7 |
| hann | 201 | 13,1 | 15,4 | 43,9 | 44 | 95,3 |

Para ver dónde actúa el filtro se pasa un chirp de 0 a 500 Hz en 5 s (f(t) = 100·t) por el pasabajos de 100 Hz con 101 coeficientes (Figura 8). La salida conserva la amplitud mientras f(t) < 100 Hz, cae alrededor de t = 1 s (donde f(t) = fc) y queda bajo −50 dB desde t ≈ 1,2 s. La ganancia medida por tramos coincide con |H(f(t))| promediada en cada tramo, con diferencias menores a 3 % (panel inferior). Las pruebas del módulo verifican ganancia 1 ± 0,02 en la banda de paso y menos de −40 dB en la de rechazo para los cuatro filtros, simetría de los coeficientes y que `filtrar` no desplaza un pulso.

![](figuras/F8_chirp.png)

**Figura 8.** Chirp de 0 a 500 Hz antes y después del pasabajos, y ganancia a lo largo del tiempo.

## 3. Caso A: limpieza de ECG y detección de latidos

### 3.1 Datos y contaminación controlada

Se usan los registros 100, 101 y 103 de MIT-BIH [2] (limpios), 105 y 108 (difíciles), canal MLII a fs = 360 Hz, unos 30 minutos cada uno (650 000 muestras), con las anotaciones de latido de los cardiólogos (se descartan las que no son latidos, como ritmo o ruido). Los ruidos `bw` (deriva) y `ma` (muscular) son de la base NST [3] y la red se genera como un tono de 50 Hz más su tercer armónico de amplitud 1/3. Cada ruido se lleva a media cero y potencia unitaria, se suman con el mismo peso y el total se escala para el SNR pedido (12, 6 y 0 dB) respecto de la potencia del ECG sin su media, s_ref. El SNR de una señal y es

```
SNR(y) = 10 · log10( P(s_ref) / P(y − s_ref) )                     (7)
```

medido siempre contra s_ref y sin pasarla por ningún filtro. Así penaliza tanto el ruido que queda como cualquier deformación del QRS. Como s_ref conserva su propia deriva, que la limpieza también quita, cada registro tiene un **techo** de SNR: el que se obtiene al aplicar la cadena de limpieza L a s_ref sin ruido. Para separar las dos causas de error, el error total L(x) − s_ref se descompone en el ruido que queda, L(x) − L(s_ref), y la distorsión, L(s_ref) − s_ref, que mide el techo. El **SNR del ruido residual** usa solo el primer término:

```
SNR_res = 10 · log10( P(s_ref) / P(L(x) − L(s_ref)) )               (8)
```

### 3.2 Análisis espectral

La Figura 9 muestra los espectros del registro 100, de cada ruido y de la mezcla a 6 dB. La energía del QRS ocupa de 5 a unos 25 Hz y decae sobre ese rango (de −38 dB a 20 Hz a cerca de −55 dB en 50 Hz); bajo 5 Hz hay armónicos de la frecuencia cardíaca (ondas P y T). La deriva `bw` vive bajo 0,5 Hz, con una cola que cae hasta −60 dB hacia 1 Hz. El ruido muscular `ma` es de banda ancha y también arrastra componentes lentas. La red aparece como líneas en 50 y 150 Hz. Además, los registros traen interferencia propia de 60 Hz y de su armónico (se ven en 60 y 120 Hz), porque se grabaron con red de 60 Hz. De aquí salen las bandas de los filtros: se corta bajo 0,5 Hz, por debajo de la frecuencia cardíaca (cerca de 1 Hz) y por encima de la deriva; se corta sobre 40 Hz, que conserva el QRS y elimina 60, 120 y 150 Hz y gran parte del ruido muscular; y la red se trata de forma específica entre 48 y 52 Hz.

![](figuras/F9_espectros_ecg.png)

**Figura 9.** Espectros del ECG limpio (registro 100), de los ruidos y de la mezcla a 6 dB.

### 3.3 Limpieza

**Deriva.** Un pasaaltos FIR de 0,5 Hz a 360 Hz necesita, con Hamming y Δf = 0,5 Hz, N ≈ 3,3·fs/Δf = 2377 coeficientes, un retardo de (N − 1)/(2·fs) = 3,3 s y un costo de más de dos mil multiplicaciones por muestra. Como alternativas se estima la línea base y se resta: con medianas en cascada de 200 ms (73 muestras; elimina el QRS, que dura menos) y de 600 ms (217; elimina las ondas P y T), o con un promedio móvil de 1 s (361 muestras). La mediana se calcula por bloques de 32 768 muestras con solapamiento de media ventana, con el mismo resultado que de una sola vez pero sin una copia de más de 1 GB. La Tabla 3 y la Figura 10 comparan los tres métodos en el registro 100 con solo deriva a 6 dB.

**Tabla 3.** Tres métodos para quitar la deriva (registro 100, 650 000 muestras). El residual es la fracción de la potencia bajo 0,5 Hz que queda en la salida; la distorsión es el error cerca de los QRS al aplicar el método a la señal sin ruido.

| método | tamaño | tiempo [s] | SNR después [dB] | residual bajo 0,5 Hz [%] | distorsión QRS [%] |
|:-:|:-:|:-:|:-:|:-:|:-:|
| mediana | 73 y 217 muestras | 1,07 | 9,4 | 0,42 | 26,6 |
| promedio | 361 muestras | 0,65 | 11,5 | 0,50 | 17,4 |
| fir | 2377 coeficientes | 0,64 | 11,3 | 0,18 | 17,9 |

El FIR deja solo 0,18 % de la potencia bajo 0,5 Hz y el SNR más alto es el del promedio (11,5 dB) y el FIR (11,3 dB). La mediana alcanza 9,4 dB y distorsiona más el QRS (26,6 % frente a 17,4 %), porque su línea base absorbe parte de las ondas P y T y deja pulsos de hasta 0,1 mV sincronizados con cada latido (Figura 10, panel inferior). La distorsión incluye que cada método quita también la deriva propia del registro, por eso es alta en todos; interesan las diferencias entre ellos. Con `convolucion_fft` el FIR largo no resulta más lento que los otros (demora 0,64 s, lo mismo que el promedio; la mediana es la más lenta, con 1,07 s), así que su costo real es el retardo y el número de coeficientes. Por estos resultados, `limpiar` usa por defecto el **promedio móvil de 1 s**: tiene el mejor SNR y la menor distorsión del QRS, necesita 361 muestras en vez de 2377 coeficientes y se aplica con la misma convolución de la parte común. Restar un promedio de 1 s equivale a un pasaaltos 1 − H_prom(f): atenúa 8,8 dB en 0,5 Hz y 20 dB en 0,25 Hz, tiene −3 dB en 0,75 Hz y su ganancia vuelve a 1 en 1 Hz, donde el promedio tiene su primer nulo. El precio es un rizado de hasta +1,7 dB cerca de 1,4 Hz por los lóbulos laterales del promedio, que el FIR no tiene; por eso el FIR suprime mejor la deriva. La mediana y el FIR quedan como opciones de `limpiar`.

![](figuras/F10_linea_base.png)

**Figura 10.** Línea base estimada por los tres métodos y error resultante (registro 100).

**Red y ruido muscular.** La cadena es: línea base (promedio de 1 s), rechazabanda de 48 a 52 Hz y pasabajos de 40 Hz, con el orden dado por el ancho de transición necesario, N ≈ 3,3·fs/Δf. El rechazabanda usa Δf = 2 Hz (N = 595) para que su banda de 4 Hz cubra 50 Hz y sus variaciones; el pasabajos usa Δf = 10 Hz (N = 119), lo que deja la transición entre 35 y 45 Hz y no toca el QRS. La Tabla 4 da la ganancia exacta de cada filtro: la banda del QRS (5 a 25 Hz) pasa con menos de 0,03 dB de cambio y el corte queda en −6 dB en 40 Hz, como corresponde a un FIR por ventana. Antes de filtrar, la señal se extiende por reflexión y luego se recorta, para evitar el transitorio de borde de los filtros largos.

**Tabla 4.** Ganancia de cada filtro de la cadena en frecuencias clave.

| frecuencia [Hz] | pasabajos 40 Hz [dB] | rechazabanda 48–52 Hz [dB] | cadena [dB] |
|:-:|:-:|:-:|:-:|
| 5 | 0,0 | 0,0 | 0,0 |
| 15 | 0,0 | 0,0 | 0,0 |
| 25 | 0,0 | 0,0 | 0,0 |
| 40 | −6,0 | 0,0 | −6,0 |
| 50 | −63,8 | −57,8 | −121,6 |
| 60 | −81,4 | 0,0 | −81,3 |
| 150 | −70,9 | 0,0 | −70,9 |

### 3.4 Detector de picos R

Se implementó una versión simplificada de Pan y Tompkins [1] con convoluciones. Cada etapa se justifica con los espectros de la Figura 9 y se ve en la Figura 11:

1. **Pasabanda de 5 a 15 Hz** (297 coeficientes, transición de 4 Hz): concentra el QRS y atenúa las ondas P y T (bajo 5 Hz), la deriva y el ruido muscular (sobre 25 Hz).
2. **Derivada** con el núcleo h_d = [1, 2, 0, −2, −1]·fs/8, equivalente a (fs/8)·(x[n+2] + 2x[n+1] − 2x[n−1] − x[n−2]): realza las pendientes fuertes del QRS frente a las ondas lentas.
3. **Cuadrado**: deja todo positivo y resalta aún más las pendientes grandes.
4. **Promedio móvil de 150 ms** (54 muestras): del orden de la duración del QRS; reúne la energía de cada complejo en un solo lóbulo.
5. **Umbral adaptativo.** Los candidatos son los máximos locales de la señal integrada. Con v el valor de un pico, se actualiza SPKI ← 0,125·v + 0,875·SPKI si se acepta y NPKI ← 0,125·v + 0,875·NPKI si se rechaza, y el umbral es NPKI + 0,25·(SPKI − NPKI). La inicialización usa medianas de los primeros 8 s (los máximos de ventanas de 1 s para SPKI y la señal integrada para NPKI), para que un artefacto inicial no deje el umbral demasiado alto. El período refractario es de 200 ms (72 muestras): dentro de él solo se conserva la cumbre más alta del lóbulo y esas ondulaciones no actualizan NPKI. Si pasa más de 1,66 veces el RR promedio sin detección, se busca hacia atrás con la mitad del umbral.
6. **Ajuste del pico R**: máximo de |pasabanda| en ±75 ms de cada detección, con la salida del pasabanda (sin deriva) para que el detector funcione aunque la señal no haya pasado antes por `limpiar`.

Todas las etapas usan `filtrar`, que compensa el retardo, y la señal se extiende por reflexión en los bordes, de modo que ningún latido anotado cerca del inicio o del final se pierde por el filtrado.

![](figuras/F11_pan_tompkins.png)

**Figura 11.** Etapas del detector sobre un tramo de 5 s del registro 100.

### 3.5 Evaluación

Una detección es un acierto si cae a menos de 150 ms de una anotación; el emparejamiento es uno a uno (cada anotación y cada detección se usan una vez). Se reportan la sensibilidad Se = TP/(TP + FN) y el valor predictivo positivo VPP = TP/(TP + FP). La Tabla 5 da el SNR antes y después de limpiar y la Tabla 6 los resultados del detector, por registro y por nivel de ruido.

**Tabla 5.** SNR antes y después de limpiar (Ecuación 7), SNR del ruido residual (Ecuación 8) y techo del registro.

| registro | antes [dB] | después [dB] | residual [dB] | techo [dB] |
|:-:|:-:|:-:|:-:|:-:|
| 100 | 12 | 10,8 | 24,5 | 11,0 |
| 100 | 6 | 10,2 | 18,5 | 11,0 |
| 100 | 0 | 8,6 | 12,5 | 11,0 |
| 101 | 12 | 6,7 | 24,5 | 6,8 |
| 101 | 6 | 6,5 | 18,5 | 6,8 |
| 101 | 0 | 5,8 | 12,5 | 6,8 |
| 103 | 12 | 8,9 | 24,5 | 9,0 |
| 103 | 6 | 8,6 | 18,5 | 9,0 |
| 103 | 0 | 7,4 | 12,5 | 9,0 |

**Tabla 6.** Sensibilidad, VPP, errores y diferencia de FC media con las anotaciones.

| registro | condición | Se | VPP | FP / FN | ΔFC [lpm] |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 100 | sin ruido | 1,0000 | 1,0000 | 0 / 0 | 0,00 |
| 100 | 12 dB | 1,0000 | 1,0000 | 0 / 0 | 0,00 |
| 100 | 6 dB | 1,0000 | 1,0000 | 0 / 0 | 0,00 |
| 100 | 0 dB | 1,0000 | 1,0000 | 0 / 0 | 0,00 |
| 101 | sin ruido | 0,9995 | 0,9979 | 4 / 1 | 0,24 |
| 101 | 12 dB | 0,9995 | 0,9979 | 4 / 1 | 0,24 |
| 101 | 6 dB | 0,9995 | 0,9979 | 4 / 1 | 0,24 |
| 101 | 0 dB | 0,9995 | 0,9979 | 4 / 1 | 0,24 |
| 103 | sin ruido | 0,9995 | 1,0000 | 0 / 1 | 0,03 |
| 103 | 12 dB | 0,9995 | 1,0000 | 0 / 1 | 0,03 |
| 103 | 6 dB | 0,9995 | 1,0000 | 0 / 1 | 0,03 |
| 103 | 0 dB | 1,0000 | 1,0000 | 0 / 0 | 0,00 |
| 105 | sin ruido | 0,9946 | 0,9869 | 34 / 14 | 1,55 |
| 108 | sin ruido | 0,9972 | 0,9977 | 4 / 5 | 0,33 |

**SNR.** La limpieza quita la mayor parte del ruido agregado: el SNR del ruido residual sube a 24,5, 18,5 y 12,5 dB con entradas de 12, 6 y 0 dB, es decir, 12,5 dB de mejora en todos los niveles y registros. Las cifras son idénticas entre registros porque la cadena es lineal: con x = s_ref + r, el ruido que queda es L(x) − L(s_ref) = L(r). Además r es la misma mezcla de ruidos en los tres registros, escalada según la potencia de cada uno, así que esa potencia se cancela en el cociente y la mejora depende solo de cuánto atenúa L esa mezcla: deja el 5,6 % de su potencia. El SNR total, en cambio, queda limitado por el techo de cada registro (11,0, 6,8 y 9,0 dB en el 100, 101 y 103), que mide la distorsión y la deriva propia que la cadena quita de la señal limpia. Por eso con 12 dB de entrada el SNR total no sube: la entrada ya estaba sobre el techo, aunque el ruido residual quedó 12 dB más abajo. Con 6 y 0 dB el SNR total sí mejora en los tres registros. En el 101 el 22 % de la potencia está bajo 0,5 Hz (en el 100 es 7 % y en el 103 13 %): esa deriva propia es la que baja su techo.

**Detección.** En los registros limpios la sensibilidad es de al menos 0,999 y el VPP de al menos 0,997 en todas las condiciones, incluso con 0 dB, y la FC media difiere de la anotada en menos de 0,25 lpm. El detector casi no depende del nivel de ruido agregado, lo que es coherente con que su pasabanda de 5 a 15 Hz descarte la mayor parte del ruido fuera del QRS (no se midió por separado el aporte de cada etapa). Los 4 falsos positivos del 101 están en dos artefactos del propio registro (en 175 s y 320 s, de 3 a 4 mV pico a pico); con la mediana como línea base desaparecen, porque la mediana ignora impulsos aislados, pero en los registros difíciles la mediana da más falsos positivos (36 y 6, frente a 34 y 4), así que en detección los métodos quedan empatados y la elección del promedio se decide por el SNR y la distorsión.

En los registros difíciles el detector tiene sensibilidad de 0,995 (105) y 0,997 (108), pero el VPP baja a 0,987 en el 105 y la FC media se desvía 1,6 lpm, por los falsos positivos. La Figura 12 muestra los tramos de peor desempeño. En el 105, 26 de los 34 falsos positivos y 12 de los 14 falsos negativos están entre 1195 y 1340 s, donde el ruido (desviación estándar de la señal menos la limpia) es de 0,5 a 0,7 mV, unas diez veces el nivel habitual del registro (0,06 mV); el peor tramo, 1321 a 1331 s, tiene oscilaciones de varios mV y 7 falsos positivos seguidos. En el 108 el QRS es de polaridad negativa y baja amplitud (unos −0,4 mV, frente a 1,5 mV en el 105) y los errores aparecen en ráfagas de ruido de cerca de 1 mV: los 4 falsos positivos y 3 de los 5 falsos negativos están entre 1650 y 1760 s. Con un QRS pequeño, esas ráfagas igualan la energía del complejo. En la Figura 13 los falsos positivos del 105 se ven como picos espurios de la frecuencia cardíaca, mientras que en el 100 la FC detectada sigue a la anotada.

![](figuras/F12_fallas.png)

**Figura 12.** Tramos con más errores en los registros difíciles (acierto, falso positivo y falso negativo).

![](figuras/F13_frecuencia_cardiaca.png)

**Figura 13.** Frecuencia cardíaca instantánea detectada y anotada.

## 4. Discusión crítica

- **El SNR "después" mide más que el ruido que queda.** Como la referencia no se filtra, el SNR total incluye la deformación del QRS y la deriva propia que se quita, y no puede superar el techo del registro. Por eso se reporta también el SNR del ruido residual: medir solo contra la señal limpia filtrada escondería la distorsión, y medir solo contra la referencia sin filtrar escondería cuánto ruido se quitó. Con las dos cifras y el techo, el error queda repartido entre sus causas.
- **La referencia limita lo que se puede concluir.** Los registros "limpios" de MIT-BIH no lo son del todo: traen deriva propia (22 % de la potencia del 101 está bajo 0,5 Hz) e interferencia de 60 Hz. Una referencia ideal sería un ECG sintético o un registro con la deriva anotada; con datos reales, el techo cuantifica ese límite en lugar de ignorarlo.
- **La mediana en cascada no es neutral.** Es la peor de las tres en distorsión del QRS y SNR (Tabla 3): su línea base absorbe parte de las ondas P y T. Es robusta a picos aislados (en el 101 elimina los 4 falsos positivos, que caen en artefactos), lo que la haría preferible con artefactos impulsivos, pero en estos registros el promedio móvil rinde mejor con una sola convolución, y el FIR tiene la mejor supresión de deriva a cambio de 3,3 s de retardo (irrelevante fuera de línea, decisivo en un monitor en tiempo real).
- **El rechazabanda de 48–52 Hz es redundante en esta cadena.** El pasabajos de 40 Hz con 119 coeficientes ya deja los 50 Hz en −64 dB (Tabla 4), así que el rechazabanda de 595 coeficientes, el filtro más caro, agrega −58 dB que no se necesitan. Se conservó porque el enunciado pide usar los filtros de la parte común contra la red y porque da margen si se bajara el orden del pasabajos. La comparación "solo pasabajos contra cadena completa" medida con SNR y detección no se hizo; aquí solo se compara la ganancia de los filtros. El rechazabanda sí haría falta con un pasabajos de transición más ancha; además, la interferencia real de MIT-BIH es de 60 Hz, que el rechazabanda no toca y el pasabajos sí elimina.
- **Falla del detector.** Los errores se concentran donde el ruido supera la amplitud del QRS (105) o el QRS es pequeño (108). El detector usa un solo canal y un umbral con memoria corta; un umbral con el nivel de ruido local, dos canales (MLII y V1) o un detector con plantilla (filtro adaptado) deberían resistir mejor. También se pueden descartar tramos con ruido evidente en vez de contarlos como latidos.
- **Alternativas de limpieza.** Un filtro de fase cero (filtrar hacia delante y hacia atrás) o un filtro adaptativo con una referencia de red evitarían el retardo del FIR largo; una descomposición wavelet separa deriva y QRS sin fijar bandas a mano.
- **Límites de la evaluación.** Se usan cinco registros y solo anotaciones de latido, sin clasificar arritmias. La tolerancia de 150 ms es holgada: la localización del pico R medida contra las anotaciones tiene un error de 0 a 3 ms en los registros limpios, salvo un latido a menos de 100 ms del borde, que puede desplazarse hasta 50 ms por la reflexión. Los tiempos y el cruce de la convolución dependen de la máquina y de la implementación.

## 5. Conclusiones

- Las herramientas propias (muestreo, DFT/FFT, convolución, FIR por ventana) coinciden con la teoría y con `np.fft`, `np.convolve` y `scipy.signal.freqz` dentro de 10⁻⁹; las medidas de resolución, fuga y atenuación concuerdan con lo esperado, y las de costo también, salvo el efecto de la memoria caché en las FFT más largas.
- La resolución la fija la duración T (Δf = 1/T), no el relleno con ceros; el rango dinámico lo fija la ventana: Hann hace visible un tono 60 dB bajo otro, la rectangular no.
- Para limpiar el ECG se eligieron bandas desde el espectro (0,5 Hz, 40 Hz, 48–52 Hz) y órdenes desde el ancho de transición (N ≈ 3,3·fs/Δf). El detector de picos R logra sensibilidad de al menos 0,999 y VPP de al menos 0,997 en los registros limpios con ruido de hasta 0 dB, y falla de forma localizada en los difíciles.
- Todo el trabajo es reproducible con `docker compose run --rm lab1` y está probado con señales sintéticas en el CI.

## Referencias

1. J. Pan y W. J. Tompkins, "A Real-Time QRS Detection Algorithm", *IEEE Trans. Biomed. Eng.*, vol. 32, n.º 3, pp. 230–236, 1985.
2. G. B. Moody y R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database", *IEEE Eng. Med. Biol. Mag.*, vol. 20, n.º 3, pp. 45–50, 2001.
3. G. B. Moody, W. K. Muldrow y R. G. Mark, "A noise stress test for arrhythmia detectors", *Computers in Cardiology*, vol. 11, pp. 381–384, 1984.
4. L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier transform", *IEEE Trans. Audio Electroacoust.*, vol. 18, n.º 4, pp. 451–455, 1970.
5. F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform", *Proc. IEEE*, vol. 66, n.º 1, pp. 51–83, 1978.
6. A. V. Oppenheim y R. W. Schafer, *Discrete-Time Signal Processing*, 3.ª ed., Pearson, 2010.
