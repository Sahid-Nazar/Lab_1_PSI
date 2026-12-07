#set document(title: "Laboratorio 1 · Del muestreo al filtrado")
#set page(paper: "a4", margin: (x: 1.7cm, y: 1.6cm), numbering: "1", number-align: center)
#set text(font: "New Computer Modern", size: 9.5pt, lang: "es")
#set par(justify: true, leading: 0.52em, spacing: 0.65em)
#set heading(numbering: "1.1")
#show heading: set block(above: 0.85em, below: 0.45em)
#show heading.where(level: 1): set text(size: 11.5pt)
#show heading.where(level: 2): set text(size: 10pt)
#set math.equation(numbering: "(1)")
#show math.equation: set block(above: 0.5em, below: 0.5em)
#set figure(gap: 0.4em)
#show figure: set block(above: 0.7em, below: 0.7em)
#show figure.caption: set text(size: 8.5pt)
#set table(
  stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
  inset: (x: 4pt, y: 2.2pt),
)
#show table: set text(size: 8.3pt)

// ---- utilidades: las tablas se leen de los CSV que genera psi-lab1 ----
#let leer(nombre) = csv("/resultados/tablas/" + nombre + ".csv", row-type: dictionary)
#let num(x, d: 2) = {
  // los valores no medidos se guardan como "nan"
  if lower(x) == "nan" { return "–" }
  let v = calc.round(float(x), digits: d)
  // un valor que redondea a cero no lleva signo
  let v = if v == 0 { 0.0 } else { v }
  let s = str(v)
  if d == 0 { return s }
  // decimales fijos y coma decimal
  let p = s.split(".")
  let dec = if p.len() > 1 { p.at(1) } else { "" }
  p.at(0) + "," + dec + "0" * (d - dec.len())
}
#let fig(nombre, ancho: 100%) = image("/resultados/figuras/" + nombre + ".png", width: ancho)

// ---- encabezado ----
#align(center)[
  #text(size: 15pt, weight: "bold")[Laboratorio 1 · Del muestreo al filtrado] \
  #v(0.2em)
  #text(size: 10.5pt)[Procesamiento de Señales e Imágenes (13318) · 2-2026 · Opción A: ECG]
]
#v(0.3em)
#let pendiente = text(fill: rgb("#b00020"))[por definir]
#align(center)[
  #table(
    columns: 3,
    align: (left, left, left),
    table.header[Integrante (usuario de GitHub)][Rol][Contribución principal],
    [Sahid-Nazar], pendiente, pendiente,
    [marito1226], pendiente, pendiente,
    [Wibloop], pendiente, pendiente,
    pendiente, pendiente, pendiente,
    pendiente, pendiente, pendiente,
  )
]

= Objetivo y alcance

Se construyen desde cero, usando solo NumPy, las herramientas de las unidades 1 y 2 (muestreo, DFT y FFT, convolución y filtros FIR por ventana), se validan con señales cuyo resultado se conoce por teoría y se aplican al caso A: limpiar electrocardiogramas de MIT-BIH contaminados con deriva de línea base, ruido muscular y red eléctrica, y detectar cada latido para estimar la frecuencia cardíaca. Cada parámetro se justifica con un argumento espectral o con un experimento. Las figuras y tablas las produce el comando `psi-lab1` (`docker compose run --rm lab1`) y se guardan en `resultados/figuras` (F1 a F13) y `resultados/tablas`; este informe lee las tablas directamente de esos archivos.

*Bibliotecas.* La parte común usa solo NumPy, sin `np.fft` ni `scipy`; una prueba recorre el código y lo verifica. En el caso ECG `wfdb` se usa solo para leer los registros. `np.fft` aparece únicamente en la medida de tiempos de la @fig-f2 y en la potencia bajo 0,5 Hz de la @tab-linea-base. `scipy.signal` se usa solo en las pruebas, como referencia.

= Parte común

== Muestreo y aliasing

Al muestrear $x(t) = cos(2 pi f t)$ cada $1\/f_s$ se obtiene $x[n] = cos(2 pi f n \/ f_s)$. Como $n$ es entero, sumar a $f$ un múltiplo de $f_s$ no cambia las muestras, porque $cos(2 pi (f + k f_s) n \/ f_s) = cos(2 pi f n \/ f_s + 2 pi k n)$, y como el coseno es par, $f$ y $-f$ tampoco se distinguen. Basta entonces reducir $f$ módulo $f_s$ y reflejar lo que supera $f_s \/ 2$:

$ f_a = cases(r quad "si" r <= f_s \/ 2, f_s - r quad "si" r > f_s \/ 2) quad "con" r = abs(f) "mod" f_s $ <eq-alias>

La @tab-alias muestra que {3, 7, 13, 23} Hz con $f_s = 10$ Hz se ven todas como 3 Hz. La frecuencia medida es el pico del espectro de 10 s de señal (resolución de 0,1 Hz) y coincide con la predicha. La @fig-f1 muestra dos de ellas, 3 y 13 Hz, con exactamente las mismas muestras. Una prueba adicional comprueba, para 50 pares $(f, f_s)$ aleatorios con semilla fija, que el pico del espectro cae a menos de una resolución $f_s \/ N$ de la frecuencia predicha.

#grid(
  columns: (5.6cm, 1fr),
  gutter: 8pt,
  align: horizon,
  [#figure(
    table(
      columns: 4,
      align: center,
      table.header[$f$ [Hz]][predicha][medida][error],
      ..leer("T1_alias").map(f => (num(f.f_hz, d: 0), num(f.alias_predicho_hz, d: 1), num(f.alias_medido_hz, d: 1), num(f.error_hz, d: 1))).flatten(),
    ),
    caption: [Frecuencia aparente [Hz] con $f_s = 10$ Hz.],
  ) <tab-alias>],
  [#figure(fig("F1_aliasing"), caption: [Dos senoidales distintas con las mismas muestras.]) <fig-f1>],
)

== DFT, resolución y fuga espectral

La DFT y su inversa son

$ X[k] = sum_(n=0)^(N-1) x[n] e^(-j 2 pi k n \/ N), quad x[n] = 1/N sum_(k=0)^(N-1) X[k] e^(j 2 pi k n \/ N) . $ <eq-dft>

`dft` y `idft` evalúan la definición, O(N²), por bloques de filas de la matriz de Fourier para no guardar la matriz completa (con $N = 4096$ pesaría unos 270 MB). Para el espectro y las demás herramientas se escribió una FFT propia: radix-2 iterativa y vectorizada (inversión de bits y $log_2 N$ etapas de mariposa) cuando $N$ es potencia de 2, y el algoritmo de Bluestein [4] para cualquier otro largo. Este escribe $k n = (k^2 + n^2 - (k - n)^2) \/ 2$, con lo que la DFT es una convolución con un chirp que se calcula con la FFT radix-2:

$ X[k] = e^(-j pi k^2 \/ N) sum_(n=0)^(N-1) (x[n] e^(-j pi n^2 \/ N)) e^(j pi (k-n)^2 \/ N) . $ <eq-bluestein>

El chirp se calcula con $k^2 mod 2N$ en enteros antes de multiplicar por $pi \/ N$, para no perder precisión con $N$ grande. `espectro` multiplica por la ventana, calcula la FFT, toma $k = 0 dots floor(N \/ 2)$ y divide por $sum w$ (duplicando salvo en DC y Nyquist), de modo que un tono de amplitud $A$ aparece con amplitud $A$ con cualquier ventana. Las pruebas comparan contra `np.fft.fft` con tolerancia $10^(-9)$ (incluido $N = 100 003$), verifican $x = "idft"("dft"(x))$, la simetría $X[N-k] = overline(X[k])$ para $x$ real y Parseval.

*Costo.* La @fig-f2 mide el tiempo de cada rutina (cada punto se repite hasta acumular al menos 20 ms y se toma el mínimo). La pendiente ajustada para la DFT en $N >= 2^7$ es #num(leer("F2_pendientes").at(0).pendiente_log_log): corresponde a O(N²). Para las FFT la pendiente es #num(leer("F2_pendientes").at(1).pendiente_log_log) (NumPy) y #num(leer("F2_pendientes").at(2).pendiente_log_log) (propia), ajustada solo para $N >= 2^16$: con $N$ pequeño domina el costo fijo de cada llamada y la curva es casi plana; la pendiente local de $N log N$ es algo mayor que 1 (cerca de 1,07 en ese rango), de modo que ambas corresponden a O(N log N). La FFT propia es unas diez veces más lenta que la de NumPy, pero crece igual. En $N = 2^12$ la DFT demora unos 0,6 s y la FFT menos de 1 ms.

*Resolución.* Una ventana de duración $T$ resuelve frecuencias separadas por $Delta f = 1 \/ T$. Con tonos de 50 y 52 Hz ($f_s = 1000$ Hz), la @fig-f3 dibuja los bins de la DFT (puntos) sobre el espectro interpolado con $16 N$ puntos (línea gris), que aproxima la transformada continua. Desde $T = "0,5"$ s, cuando $1 \/ T = 2$ Hz iguala la separación, la transformada ya tiene un valle en 51 Hz (#num(leer("F3_separacion").at(1).valle_en_51hz_db, d: 1) dB; su profundidad depende de la fase relativa de los tonos, aquí en fase). Pero la DFT sin relleno solo tiene bins en 50 y 52 Hz, así que se ve una meseta: el valle cae entre dos bins. Desde $T = 1$ s ($Delta f = 1$ Hz) hay un bin en 51 Hz, que vale cero, y los dos picos se separan también en la DFT. Con $T = "0,25"$ s ($Delta f = 4$ Hz) los tonos forman un solo pico, sin valle (#num(leer("F3_separacion").at(0).valle_en_51hz_db, d: 1) dB). El relleno con ceros hasta $8 N$ no ayuda: evalúa la misma transformada en una grilla más fina, así que el pico se ve más suave pero el valle sigue en #num(leer("F3_separacion").at(4).valle_en_51hz_db, d: 1) dB. Mejora la apariencia, no la resolución, que la fija $T$.

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  align: horizon,
  [#figure(fig("F2_tiempos_dft"), caption: [Tiempo de `dft`, de `np.fft.fft` y de la FFT propia.]) <fig-f2>],
  [#figure(fig("F3_resolucion"), caption: [Tonos de 50 y 52 Hz según $T$, y con $n_"fft" = 8 N$: bins de la DFT y espectro interpolado.]) <fig-f3>],
)

*Fuga.* Un tono de 50 Hz de amplitud 1 y otro de 80 Hz de amplitud $10^(-3)$ (−60 dB), con $f_s = 1000$ Hz y $N = 1024$ (51,2 ciclos, de modo que hay fuga), se comparan con ventana rectangular y de Hann en la @fig-f4. Con la rectangular los lóbulos laterales decaen lento y la fuga del tono fuerte en 80 Hz es de #num(leer("F4_fuga").at(0).fuga_sola_en_80hz_db, d: 0) dB, mayor que el tono débil (−60 dB): queda enterrado (la diferencia entre el espectro con y sin el tono débil es de #num(leer("F4_fuga").at(0).diferencia_db, d: 2) dB). Con Hann la fuga baja a #num(leer("F4_fuga").at(1).fuga_sola_en_80hz_db, d: 0) dB y el tono se distingue con #num(leer("F4_fuga").at(1).diferencia_db, d: 0) dB de margen. El costo es un lóbulo principal el doble de ancho (menor resolución): la ventana se elige por rango dinámico o por resolución, según el problema.

== Convolución

La convolución lineal de $x$ (largo $N$) con $h$ (largo $M$) tiene largo $N + M - 1$ y cuesta O(N M):

$ y[n] = sum_k x[k] h[n - k] quad arrow.l.r.double quad Y = X dot H . $ <eq-conv>

`convolucion_directa` suma copias desplazadas y escaladas del arreglo más largo. `convolucion_fft` rellena con ceros hasta una potencia de 2 $L >= N + M - 1$, multiplica las FFT y vuelve al tiempo. Sin ese relleno, con $L < N + M - 1$, el producto de DFT calcula una convolución *circular*: las muestras del resultado lineal con índice $>= L$ se pliegan sobre el inicio,

$ y_c [n] = sum_m y[n + m L] . $ <eq-circ>

La @fig-f5 lo muestra con $x$ de 16 muestras y $h$ de 5: solo las primeras $M - 1 = 4$ muestras difieren, que es donde cae la cola plegada, y el resto coincide con la lineal. Las pruebas verifican coincidencia con `np.convolve` (incluidos largos 1), el desplazamiento por un impulso, la conmutatividad y que la circular es la lineal plegada.

La @fig-f6 compara los tiempos para una señal de 8192 muestras. La directa crece linealmente con el largo del filtro $M$ y la FFT casi no depende de $M$ (su costo lo fija $L = 16 384$). Con esta implementación la FFT conviene desde $M approx$ #num(leer("F6_cruce").at(0).largo_filtro_de_cruce, d: 0) coeficientes. El cruce depende de la implementación (la directa es una suma vectorizada por coeficiente, mucho más rápida que un doble bucle en Python) y de la máquina, por lo que sirve como orden de magnitud, no como valor universal.

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  align: horizon,
  [#figure(fig("F4_fuga"), caption: [Tono débil de −60 dB junto a uno fuerte: rectangular y Hann.]) <fig-f4>],
  [#figure(fig("F5_circular"), caption: [Convolución lineal y circular sin relleno.]) <fig-f5>],
)

#figure(fig("F6_tiempos_convolucion", ancho: 52%), caption: [Tiempo de la convolución directa y por FFT según el largo del filtro.]) <fig-f6>

== Filtros FIR por ventana

El pasabajos ideal de corte $f_c$ tiene respuesta al impulso $(2 f_c \/ f_s) "sinc"(2 f_c (n - M) \/ f_s)$, infinita. Se trunca a $N$ coeficientes, con retardo $M = (N - 1) \/ 2$, se multiplica por una ventana $w[n]$ y se normaliza para que $sum h = 1$ (ganancia 1 en DC):

$ h_("pb")[n] = (2 f_c)/(f_s) "sinc"((2 f_c (n - M))/(f_s)) w[n], quad w_"Hann"[n] = "0,5" - "0,5" cos((2 pi n)/(N - 1)), quad w_"Hamming"[n] = "0,54" - "0,46" cos((2 pi n)/(N - 1)) . $ <eq-fir>

Los demás filtros salen del pasabajos sin diseñar nada nuevo. La inversión espectral $h_("pa") = delta[n - M] - h_("pb")$ da el pasaaltos; el pasabanda es $h_("pb")(f_2) - h_("pb")(f_1)$, y el rechazabanda es $h_("pb")(f_1) + h_("pa")(f_2) = delta[n - M] - h_("bp")$. Un FIR simétrico de largo par tiene un cero obligado en $f_s \/ 2$, así que no puede ser pasaaltos ni rechazabanda: con $N$ par esos dos filtros lanzan `ValueError` (igual que `scipy.signal.firwin`), en lugar de cambiar el largo en silencio. `filtrar` aplica $h$ por FFT y descarta los primeros $(N - 1) \/ 2$ muestras, de modo que la salida no se desplaza.

En la @fig-f7 y la @tab-filtros se barren $N in {21, 51, 101, 201}$ y las ventanas rectangular, Hamming y Hann para $f_c = 100$ Hz y $f_s = 1000$ Hz. La banda de transición se mide desde que $|H|$ baja de −1 dB hasta el primer mínimo local bajo −15 dB después de $f_c$, y la atenuación es el máximo de $|H|$ más allá de ese mínimo. La atenuación depende solo de la ventana y no de $N$: unos 21 dB con la rectangular (el rizado de Gibbs no mejora al agregar coeficientes), 44 dB con Hann y 53 dB con Hamming, como predice la teoría [5]. El ancho de transición sí es proporcional a $1 \/ N$, con constantes teóricas $"0,9" f_s \/ N$, $"3,1" f_s \/ N$ y $"3,3" f_s \/ N$ para rectangular, Hann y Hamming; lo medido queda entre 0,79 y 1,25 veces lo teórico, porque la medición va de −1 dB al primer nulo y no abarca toda la transición. Estas constantes son las que se usan después para elegir el orden: $N approx "3,3" f_s \/ Delta f$ con Hamming.

#figure(fig("F7_respuesta_filtros", ancho: 86%), caption: [$|H(f)|$ del pasabajos de 100 Hz según ventana y número de coeficientes.]) <fig-f7>

#figure(
  table(
    columns: 7,
    align: center,
    table.header[ventana][$N$][ancho medido [Hz]][ancho teórico [Hz]][atenuación medida [dB]][atenuación teórica [dB]][$f_(-1"dB")$ [Hz]],
    ..leer("T2_filtros").map(f => (f.ventana, num(f.n_coef, d: 0), num(f.ancho_medido_hz, d: 1), num(f.ancho_teorico_hz, d: 1), num(f.atenuacion_medida_db, d: 1), num(f.atenuacion_teorica_db, d: 0), num(f.f_menos_1db_hz, d: 1))).flatten(),
  ),
  caption: [Banda de transición y atenuación del pasabajos de 100 Hz, medidas y teóricas.],
) <tab-filtros>

Para ver dónde actúa el filtro se pasa un chirp de 0 a 500 Hz en 5 s ($f(t) = 100 t$) por el pasabajos de 100 Hz con 101 coeficientes (@fig-f8). La salida conserva la amplitud mientras $f(t) < 100$ Hz, cae alrededor de $t = 1$ s (donde $f(t) = f_c$) y queda bajo −50 dB desde $t approx "1,2"$ s. La ganancia medida por tramos coincide con $|H(f(t))|$ promediada en cada tramo, con diferencias menores a 3 % (panel inferior). Las pruebas del módulo verifican ganancia 1 ± 0,02 en la banda de paso y menos de −40 dB en la de rechazo para los cuatro filtros, simetría de los coeficientes y que `filtrar` no desplaza un pulso.

#figure(fig("F8_chirp", ancho: 78%), caption: [Chirp de 0 a 500 Hz antes y después del pasabajos, y ganancia a lo largo del tiempo.]) <fig-f8>

= Caso A: limpieza de ECG y detección de latidos

== Datos y contaminación controlada

Se usan los registros 100, 101 y 103 de MIT-BIH [2] (limpios), 105 y 108 (difíciles), canal MLII a $f_s = 360$ Hz, unos 30 minutos cada uno (650 000 muestras), con las anotaciones de latido de los cardiólogos (se descartan las que no son latidos, como ritmo o ruido). Los ruidos `bw` (deriva) y `ma` (muscular) son de la base NST [3] y la red se genera como un tono de 50 Hz más su tercer armónico de amplitud 1/3. Cada ruido se lleva a media cero y potencia unitaria, se suman con el mismo peso y el total se escala para el SNR pedido (12, 6 y 0 dB) respecto de la potencia del ECG sin su media, $s_"ref"$. El SNR de una señal $y$ es

$ "SNR"(y) = 10 log_10 (P(s_"ref") / P(y - s_"ref")) , $ <eq-snr>

medido siempre contra $s_"ref"$ y sin pasarla por ningún filtro. Así penaliza tanto el ruido que queda como cualquier deformación del QRS. Como $s_"ref"$ conserva su propia deriva, que la limpieza también quita, cada registro tiene un *techo* de SNR: el que se obtiene al aplicar la cadena $L$ a $s_"ref"$ sin ruido. Para separar las dos causas de error, el error total $L(x) - s_"ref"$ se descompone en el ruido que queda, $L(x) - L(s_"ref")$, y la distorsión, $L(s_"ref") - s_"ref"$, que mide el techo. El *SNR del ruido residual* usa solo el primer término:

$ "SNR"_"res" = 10 log_10 (P(s_"ref") / P(L(x) - L(s_"ref"))) . $ <eq-snr-res>

== Análisis espectral

La @fig-f9 muestra los espectros del registro 100, de cada ruido y de la mezcla a 6 dB. La energía del QRS ocupa de 5 a unos 25 Hz y decae sobre ese rango (de −38 dB a 20 Hz a cerca de −55 dB en 50 Hz); bajo 5 Hz hay armónicos de la frecuencia cardíaca (ondas P y T). La deriva `bw` vive bajo 0,5 Hz, con una cola que cae hasta −60 dB hacia 1 Hz. El ruido muscular `ma` es de banda ancha y también arrastra componentes lentas. La red aparece como líneas en 50 y 150 Hz. Además, los registros traen interferencia propia de 60 Hz y de su armónico (se ven en 60 y 120 Hz), porque se grabaron con red de 60 Hz. De aquí salen las bandas de los filtros: se corta bajo 0,5 Hz, por debajo de la frecuencia cardíaca (cerca de 1 Hz) y por encima de la deriva; se corta sobre 40 Hz, que conserva el QRS y elimina 60, 120 y 150 Hz y gran parte del ruido muscular; y la red se trata de forma específica entre 48 y 52 Hz.

#figure(fig("F9_espectros_ecg", ancho: 84%), caption: [Espectros del ECG limpio (registro 100), de los ruidos y de la mezcla a 6 dB.]) <fig-f9>

== Limpieza

*Deriva.* Un pasaaltos FIR de 0,5 Hz a 360 Hz necesita, con Hamming y $Delta f = "0,5"$ Hz, $N approx "3,3" f_s \/ Delta f = 2377$ coeficientes, un retardo de $(N - 1) \/ (2 f_s) = "3,3"$ s y, para $N = 2377$, un costo de más de dos mil multiplicaciones por muestra. Como alternativas se estima la línea base y se resta: con medianas en cascada de 200 ms (73 muestras; elimina el QRS, que dura menos) y de 600 ms (217; elimina las ondas P y T), o con un promedio móvil de 1 s (361 muestras). La mediana se calcula por bloques de 32 768 muestras con solapamiento de media ventana, con el mismo resultado que de una sola vez pero sin una copia de más de 1 GB. La @tab-linea-base y la @fig-f10 comparan los tres métodos en el registro 100 con solo deriva a 6 dB.

#let t3 = leer("T3_linea_base")
#figure(
  table(
    columns: 6,
    align: (left, left, center, center, center, center),
    table.header[método][tamaño][tiempo [s]][SNR después [dB]][residual bajo 0,5 Hz [%]][distorsión QRS [%]],
    ..t3.map(f => (f.metodo, f.tamano, num(f.tiempo_s, d: 2), num(f.snr_db_despues, d: 1), num(f.potencia_residual_bajo_0_5hz_pct, d: 2), num(f.distorsion_qrs_pct, d: 1))).flatten(),
  ),
  caption: [Tres métodos para quitar la deriva (registro 100, 650 000 muestras). El residual es la fracción de la potencia bajo 0,5 Hz que queda en la salida; la distorsión es el error cerca de los QRS al aplicar el método a la señal sin ruido.],
) <tab-linea-base>

El FIR deja solo #num(t3.at(2).potencia_residual_bajo_0_5hz_pct, d: 2) % de la potencia bajo 0,5 Hz y el SNR más alto es el del promedio (#num(t3.at(1).snr_db_despues, d: 1) dB) y el FIR (#num(t3.at(2).snr_db_despues, d: 1) dB). La mediana alcanza #num(t3.at(0).snr_db_despues, d: 1) dB y distorsiona más el QRS (#num(t3.at(0).distorsion_qrs_pct, d: 1) % frente a #num(t3.at(1).distorsion_qrs_pct, d: 1) %), porque su línea base absorbe parte de las ondas P y T y deja pulsos de hasta 0,1 mV sincronizados con cada latido (@fig-f10, panel inferior). La distorsión incluye que cada método quita también la deriva propia del registro, por eso es alta en todos; interesan las diferencias entre ellos. Con `convolucion_fft` el FIR largo no resulta más lento que los otros (los tres demoran alrededor de 1 s), así que su costo real es el retardo y el número de coeficientes. Por estos resultados, `limpiar` usa por defecto el *promedio móvil de 1 s*: tiene el mejor SNR y la menor distorsión del QRS, necesita #t3.at(1).tamano en vez de 2377 coeficientes y se aplica con la misma convolución de la parte común. Restar un promedio de 1 s equivale a un pasaaltos $1 - H_"prom"(f)$: atenúa 8,8 dB en 0,5 Hz y 20 dB en 0,25 Hz, tiene −3 dB en 0,75 Hz y su ganancia vuelve a 1 en 1 Hz, donde el promedio tiene su primer nulo. El precio es un rizado de hasta +1,7 dB cerca de 1,4 Hz por los lóbulos laterales del promedio, que el FIR no tiene; por eso el FIR suprime mejor la deriva. La mediana y el FIR quedan como opciones de `limpiar`.

#figure(fig("F10_linea_base", ancho: 80%), caption: [Línea base estimada por los tres métodos y error resultante (registro 100).]) <fig-f10>

*Red y ruido muscular.* La cadena es: línea base (promedio de 1 s), rechazabanda de 48 a 52 Hz y pasabajos de 40 Hz, con el orden dado por el ancho de transición necesario, $N approx "3,3" f_s \/ Delta f$. El rechazabanda usa $Delta f = 2$ Hz ($N = 595$) para que su banda de 4 Hz cubra 50 Hz y sus variaciones; el pasabajos usa $Delta f = 10$ Hz ($N = 119$), lo que deja la transición entre 35 y 45 Hz y no toca el QRS. La @tab-red da la ganancia exacta de cada filtro: la banda del QRS (5 a 25 Hz) pasa con menos de 0,03 dB de cambio y el corte queda en −6 dB en 40 Hz, como corresponde a un FIR por ventana. Antes de filtrar la señal se extiende por reflexión y luego se recorta, para evitar el transitorio de borde de los filtros largos.

#let t6 = leer("T6_red")
#figure(
  table(
    columns: 4,
    align: center,
    table.header[frecuencia [Hz]][pasabajos 40 Hz [dB]][rechazabanda 48–52 Hz [dB]][cadena [dB]],
    ..t6.map(f => (num(f.frecuencia_hz, d: 0), num(f.pasabajos_40hz_db, d: 1), num(f.rechazabanda_48_52hz_db, d: 1), num(f.cadena_db, d: 1))).flatten(),
  ),
  caption: [Ganancia de cada filtro de la cadena en frecuencias clave.],
) <tab-red>

== Detector de picos R

Se implementó una versión simplificada de Pan y Tompkins [1] con convoluciones. Cada etapa se justifica con los espectros de la @fig-f9 y se ve en la @fig-f11:

+ *Pasabanda de 5 a 15 Hz* (297 coeficientes, transición de 4 Hz): concentra el QRS y atenúa las ondas P y T (bajo 5 Hz), la deriva y el ruido muscular (sobre 25 Hz).
+ *Derivada* con el núcleo $h_d = [1, 2, 0, -2, -1] f_s \/ 8$, equivalente a $(f_s \/ 8)(x[n+2] + 2 x[n+1] - 2 x[n-1] - x[n-2])$: realza las pendientes fuertes del QRS frente a las ondas lentas.
+ *Cuadrado*: deja todo positivo y resalta aún más las pendientes grandes.
+ *Promedio móvil de 150 ms* (54 muestras): del orden de la duración del QRS; reúne la energía de cada complejo en un solo lóbulo.
+ *Umbral adaptativo.* Los candidatos son los máximos locales de la señal integrada. Con $v$ el valor de un pico, se actualiza $"SPKI" arrow.l "0,125" v + "0,875" "SPKI"$ si se acepta y $"NPKI" arrow.l "0,125" v + "0,875" "NPKI"$ si se rechaza, y el umbral es $"NPKI" + "0,25" ("SPKI" - "NPKI")$. La inicialización usa medianas de los primeros 8 s (los máximos de ventanas de 1 s para SPKI y la señal integrada para NPKI), para que un artefacto inicial no deje el umbral demasiado alto. El período refractario es de 200 ms (72 muestras): dentro de él solo se conserva la cumbre más alta del lóbulo y esas ondulaciones no actualizan NPKI. Si pasa más de 1,66 veces el RR promedio sin detección, se busca hacia atrás con la mitad del umbral.
+ *Ajuste del pico R*: máximo de $|"pasabanda"|$ en $plus.minus 75$ ms de cada detección, con la salida del pasabanda (sin deriva) para que el detector funcione aunque la señal no haya pasado antes por `limpiar`.

Todas las etapas usan `filtrar`, que compensa el retardo, y la señal se extiende por reflexión en los bordes, de modo que ningún latido anotado cerca del inicio o del final se pierde por el filtrado.

#figure(fig("F11_pan_tompkins", ancho: 62%), caption: [Etapas del detector sobre un tramo de 5 s del registro 100.]) <fig-f11>

== Evaluación

Una detección es un acierto si cae a menos de 150 ms de una anotación; el emparejamiento es uno a uno (cada anotación y cada detección se usan una vez). Se reportan la sensibilidad $"Se" = "TP" \/ ("TP" + "FN")$ y el valor predictivo positivo $"VPP" = "TP" \/ ("TP" + "FP")$. La @tab-snr da el SNR antes y después de limpiar y la @tab-det los resultados del detector, por registro y por nivel de ruido.

#let t4 = leer("T4_snr")
#let t5 = leer("T5_deteccion")
#grid(
  columns: (1fr, 1.25fr),
  gutter: 10pt,
  align: top,
  [#figure(
    table(
      columns: 5,
      align: center,
      table.header[reg.][antes [dB]][después [dB]][residual [dB]][techo [dB]],
      ..t4.map(f => (f.registro, num(f.snr_antes_db, d: 0), num(f.snr_despues_db, d: 1), num(f.snr_ruido_residual_db, d: 1), num(f.techo_snr_db, d: 1))).flatten(),
    ),
    caption: [SNR antes y después de limpiar (@eq-snr), SNR del ruido residual (@eq-snr-res) y techo del registro.],
  ) <tab-snr>],
  [#figure(
    table(
      columns: 6,
      align: (left, left, center, center, center, center),
      table.header[reg.][condición][Se][VPP][FP / FN][$Delta$FC [lpm]],
      ..t5.map(f => (f.registro, f.condicion.replace("sin ruido agregado", "sin ruido"), num(f.Se, d: 4), num(f.VPP, d: 4), num(f.FP, d: 0) + " / " + num(f.FN, d: 0), num(f.error_fc_medio_lpm, d: 2))).flatten(),
    ),
    caption: [Sensibilidad, VPP, errores y diferencia de FC media con las anotaciones.],
  ) <tab-det>],
)

*SNR.* La limpieza quita la mayor parte del ruido agregado: el SNR del ruido residual sube a #num(t4.at(0).snr_ruido_residual_db, d: 1), #num(t4.at(1).snr_ruido_residual_db, d: 1) y #num(t4.at(2).snr_ruido_residual_db, d: 1) dB con entradas de 12, 6 y 0 dB, unos 12 dB de mejora en todos los niveles y registros (el ruido es el mismo en los tres registros, escalado a cada SNR). El SNR total, en cambio, queda limitado por el techo de cada registro (#num(t4.at(0).techo_snr_db, d: 1), #num(t4.at(3).techo_snr_db, d: 1) y #num(t4.at(6).techo_snr_db, d: 1) dB en el 100, 101 y 103), que mide la distorsión y la deriva propia que la cadena quita de la señal limpia. Por eso con 12 dB de entrada el SNR total no sube: la entrada ya estaba sobre el techo, aunque el ruido residual quedó 12 dB más abajo. Con 6 y 0 dB el SNR total sí mejora en los tres registros. En el 101 el 22 % de la potencia está bajo 0,5 Hz (en el 100 es 7 % y en el 103 13 %): esa deriva propia es la que baja su techo.

*Detección.* En los registros limpios la sensibilidad es de al menos 0,999 y el VPP de al menos 0,997 en todas las condiciones, incluso con 0 dB, y la FC media difiere de la anotada en menos de 0,25 lpm. El detector casi no depende del nivel de ruido agregado, lo que es coherente con que su pasabanda de 5 a 15 Hz descarte la mayor parte del ruido fuera del QRS (no se midió por separado el aporte de cada etapa). Los 4 falsos positivos del 101 están en dos artefactos del propio registro (en 175 s y 320 s, de 3 a 4 mV pico a pico); con la mediana como línea base desaparecen, porque la mediana ignora impulsos aislados, pero en los registros difíciles la mediana da más falsos positivos (36 y 6, frente a 34 y 4), así que en detección los métodos quedan empatados y la elección del promedio se decide por el SNR y la distorsión.

En los registros difíciles el detector tiene sensibilidad de #num(t5.at(12).Se, d: 3) (105) y #num(t5.at(13).Se, d: 3) (108), pero el VPP baja a #num(t5.at(12).VPP, d: 3) en el 105 y la FC media se desvía #num(t5.at(12).error_fc_medio_lpm, d: 1) lpm, por los falsos positivos. La @fig-f12 muestra los tramos de peor desempeño. En el 105, 26 de los 34 falsos positivos y 12 de los 14 falsos negativos están entre 1195 y 1340 s, donde el ruido (desviación estándar de la señal menos la limpia) es de 0,5 a 0,7 mV, unas diez veces el nivel habitual del registro (0,06 mV); el peor tramo, 1321 a 1331 s, tiene oscilaciones de varios mV y 7 falsos positivos seguidos. En el 108 el QRS es de polaridad negativa y baja amplitud (unos −0,4 mV, frente a 1,5 mV en el 105) y los errores aparecen en ráfagas de ruido de cerca de 1 mV: los 4 falsos positivos y 3 de los 5 falsos negativos están entre 1650 y 1760 s. Con un QRS pequeño, esas ráfagas igualan la energía del complejo. En la @fig-f13 los falsos positivos del 105 se ven como picos espurios de la frecuencia cardíaca, mientras que en el 100 la FC detectada sigue a la anotada.

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  align: top,
  [#figure(fig("F12_fallas"), caption: [Tramos con más errores en los registros difíciles (acierto, falso positivo y falso negativo).]) <fig-f12>],
  [#figure(fig("F13_frecuencia_cardiaca"), caption: [Frecuencia cardíaca instantánea detectada y anotada.]) <fig-f13>],
)

= Discusión crítica

- *El SNR "después" mide más que el ruido que queda.* Como la referencia no se filtra, el SNR total incluye la deformación del QRS y la deriva propia que se quita, y no puede superar el techo del registro. Por eso se reporta también el SNR del ruido residual: medir solo contra la señal limpia filtrada escondería la distorsión, y medir solo contra la referencia sin filtrar escondería cuánto ruido se quitó. Con las dos cifras y el techo, el error queda repartido entre sus causas.
- *La referencia limita lo que se puede concluir.* Los registros "limpios" de MIT-BIH no lo son del todo: traen deriva propia (22 % de la potencia del 101 está bajo 0,5 Hz) e interferencia de 60 Hz. Una referencia ideal sería un ECG sintético o un registro con la deriva anotada; con datos reales, el techo cuantifica ese límite en lugar de ignorarlo.
- *La mediana en cascada no es neutral.* Es la peor de las tres en distorsión del QRS y SNR (@tab-linea-base): su línea base absorbe parte de las ondas P y T. Es robusta a picos aislados (en el 101 elimina los 4 falsos positivos, que caen en artefactos), lo que la haría preferible con artefactos impulsivos, pero en estos registros el promedio móvil rinde mejor con una sola convolución, y el FIR tiene la mejor supresión de deriva a cambio de 3,3 s de retardo (irrelevante fuera de línea, decisivo en un monitor en tiempo real).
- *El rechazabanda de 48–52 Hz es redundante en esta cadena.* El pasabajos de 40 Hz con 119 coeficientes ya deja los 50 Hz en −64 dB (@tab-red), así que el rechazabanda de 595 coeficientes, el filtro más caro, agrega −58 dB que no se necesitan. Se conservó porque el enunciado pide usar los filtros de la parte común contra la red y porque da margen si se bajara el orden del pasabajos; la comparación "solo pasabajos contra cadena completa" medida con SNR y detección no se hizo; aquí solo se compara la ganancia de los filtros. El rechazabanda sí haría falta con un pasabajos de transición más ancha; además, la interferencia real de MIT-BIH es de 60 Hz, que el rechazabanda no toca y el pasabajos sí elimina.
- *Falla del detector.* Los errores se concentran donde el ruido supera la amplitud del QRS (105) o el QRS es pequeño (108). El detector usa un solo canal y un umbral con memoria corta; un umbral con el nivel de ruido local, dos canales (MLII y V1) o un detector con plantilla (filtro adaptado) deberían resistir mejor. También se pueden descartar tramos con ruido evidente en vez de contarlos como latidos.
- *Alternativas de limpieza.* Un filtro de fase cero (filtrar hacia delante y hacia atrás) o un filtro adaptativo con una referencia de red evitarían el retardo del FIR largo; una descomposición wavelet separa deriva y QRS sin fijar bandas a mano.
- *Límites de la evaluación.* Se usan cinco registros y solo anotaciones de latido, sin clasificar arritmias. La tolerancia de 150 ms es holgada: la localización del pico R medida contra las anotaciones tiene un error de 0 a 3 ms en los registros limpios, salvo un latido a menos de 100 ms del borde, que puede desplazarse hasta 50 ms por la reflexión. Los tiempos y el cruce de la convolución dependen de la máquina y de la implementación.

= Conclusiones

- Las herramientas propias (muestreo, DFT/FFT, convolución, FIR por ventana) coinciden con la teoría y con `np.fft`, `np.convolve` y `scipy.signal.freqz` dentro de $10^(-9)$; las medidas de pendiente, resolución, fuga y atenuación concuerdan con lo esperado.
- La resolución la fija la duración $T$ ($Delta f = 1 \/ T$), no el relleno con ceros; el rango dinámico lo fija la ventana: Hann hace visible un tono 60 dB bajo otro, la rectangular no.
- Para limpiar el ECG se eligieron bandas desde el espectro (0,5 Hz, 40 Hz, 48–52 Hz) y órdenes desde el ancho de transición ($N approx "3,3" f_s \/ Delta f$). El detector de picos R logra sensibilidad de al menos 0,999 y VPP de al menos 0,997 en los registros limpios con ruido de hasta 0 dB, y falla de forma localizada en los difíciles.
- Todo el trabajo es reproducible con `docker compose run --rm lab1` y está probado con señales sintéticas en el CI.

#v(0.3em)
#set text(size: 8.3pt)
#set par(leading: 0.45em, spacing: 0.4em)
#heading(numbering: none, level: 2)[Referencias]
#block[
  [1] J. Pan y W. J. Tompkins, “A Real-Time QRS Detection Algorithm”, _IEEE Trans. Biomed. Eng._, vol. 32, n.º 3, pp. 230–236, 1985. \
  [2] G. B. Moody y R. G. Mark, “The impact of the MIT-BIH Arrhythmia Database”, _IEEE Eng. Med. Biol. Mag._, vol. 20, n.º 3, pp. 45–50, 2001. \
  [3] G. B. Moody, W. K. Muldrow y R. G. Mark, “A noise stress test for arrhythmia detectors”, _Computers in Cardiology_, vol. 11, pp. 381–384, 1984. \
  [4] L. I. Bluestein, “A linear filtering approach to the computation of discrete Fourier transform”, _IEEE Trans. Audio Electroacoust._, vol. 18, n.º 4, pp. 451–455, 1970. \
  [5] F. J. Harris, “On the use of windows for harmonic analysis with the discrete Fourier transform”, _Proc. IEEE_, vol. 66, n.º 1, pp. 51–83, 1978. \
  [6] A. V. Oppenheim y R. W. Schafer, _Discrete-Time Signal Processing_, 3.ª ed., Pearson, 2010.
]
