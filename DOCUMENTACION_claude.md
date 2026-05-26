# Dark Frame Analyzer — Documentación del Código

**Proyecto:** Herramienta de diagnóstico de dark frames para astrofotografía  
**Cámara objetivo:** Nikon D5600 · ISO 200 · 14-bit RAW  
**Archivos:** `master_dark.py` (motor de análisis) + `app_gui.py` (interfaz gráfica)

---

## Índice

1. [Concepto general](#1-concepto-general)
2. [Glosario de términos](#2-glosario-de-términos)
3. [master_dark.py — Motor de análisis](#3-master_darkpy--motor-de-análisis)
   - [Constantes CAM](#31-constantes-cam)
   - [_leer_nef](#32-_leer_nef)
   - [analizar_gradiente_horizontal](#33-analizar_gradiente_horizontal)
   - [cargar_frames](#34-cargar_frames)
   - [ajustar_gaussiana](#35-ajustar_gaussiana)
   - [detectar_light_leak](#36-detectar_light_leak)
   - [perfil_radial](#37-perfil_radial)
   - [simular_ideal](#38-simular_ideal)
   - [generar](#39-generar)
   - [main](#310-main)
4. [app_gui.py — Interfaz gráfica](#4-app_guipy--interfaz-gráfica)
   - [Variables globales](#41-variables-globales)
   - [seleccionar_carpeta](#42-seleccionar_carpeta)
   - [_limpiar_resultados](#43-_limpiar_resultados)
   - [obtener_ultima_imagen](#44-obtener_ultima_imagen)
   - [_callback_imagen y _mostrar_resultado_imagen](#45-_callback_imagen-y-_mostrar_resultado_imagen)
   - [_worker](#46-_worker)
   - [_verificar_hilo](#47-_verificar_hilo)
   - [_mostrar_en_matplotlib](#48-_mostrar_en_matplotlib)
   - [ejecutar_proceso](#49-ejecutar_proceso)
   - [Construcción de la ventana](#410-construcción-de-la-ventana)
5. [Flujo completo de ejecución](#5-flujo-completo-de-ejecución)
6. [Panel de diagnóstico — los 6 gráficos](#6-panel-de-diagnóstico--los-6-gráficos)
7. [Criterios de calidad](#7-criterios-de-calidad)

---

## 1. Concepto general

Un **dark frame** es una fotografía tomada con la tapa puesta (sin luz), a la misma duración y temperatura que las fotos reales. Captura el **ruido intrínseco del sensor**: corriente oscura, hot pixels, banding. Usar varios dark frames apilados permite reducir ese ruido antes de procesarlas fotos astronómicas.

Este programa:
1. Carga uno o varios archivos NEF (RAW Nikon)
2. Analiza el ruido de cada imagen individualmente
3. Apila todos los frames en un **master dark** usando sigma-clipping
4. Genera un panel diagnóstico de 6 gráficos y un veredicto de calidad

---

## 2. Glosario de términos

| Término | Significado |
|---|---|
| **ADU** | Analog-to-Digital Unit — unidad de medida del valor numérico de cada píxel |
| **Black level** | Valor mínimo que reporta el sensor aunque no haya luz (600 ADU en D5600) |
| **Dark signal** | Señal real de oscuridad = media del frame − black level |
| **Hot pixel** | Píxel defectuoso que siempre reporta un valor muy alto |
| **Banding** | Franjas horizontales o verticales de ruido sistemático |
| **Light leak** | Fuga de luz que entra por el visor u otras ranuras |
| **Sigma-clip** | Técnica estadística que descarta píxeles atípicos al apilar |
| **SNR** | Signal-to-Noise Ratio — relación señal/ruido |
| **Perfil radial** | Cómo varía la señal desde el centro hacia los bordes del sensor |
| **Gradiente H** | Diferencia de señal entre el lado izquierdo y derecho del sensor |
| **R²** | Coeficiente de determinación (0 = sin tendencia, 1 = tendencia perfecta) |
| **RMS** | Root Mean Square — raíz del promedio de los cuadrados (mide dispersión) |

---

## 3. `master_dark.py` — Motor de análisis

### 3.1 Constantes CAM

```python
CAM = dict(
    black=600,          # Black level del D5600 en ADU
    white=16383,        # Valor máximo del sensor (2¹⁴ - 1)
    iso=200,            # ISO de referencia
    exp=10.0,           # Duración de exposición en segundos
    read_noise_ref=2.74,# Ruido de lectura teórico (DxOMark) en ADU
    dark_current_ref=0.02, # Corriente oscura teórica en e-/s a ~20°C
    gain=0.977,         # Factor de conversión e-/ADU
)
```

Estos valores son la **referencia teórica** de la cámara. Se usan para comparar los valores medidos contra lo que debería dar un sensor sano.

---

### 3.2 `_leer_nef(path)`

```python
def _leer_nef(path):
    with rawpy.imread(path) as r:
        return r.raw_image_visible.astype(np.float32).copy()
```

**Qué hace:** Abre un archivo NEF con `rawpy` y extrae los valores RAW del sensor como una matriz 2D de números flotantes.

- `raw_image_visible` → excluye los píxeles de máscara del borde y devuelve solo el área visible del sensor
- `.astype(np.float32)` → convierte los enteros del sensor a flotante para permitir operaciones matemáticas precisas
- `.copy()` → libera el archivo NEF de la memoria (el `with` lo cierra)

**Devuelve:** Array numpy 2D de forma `(alto, ancho)` con los valores crudos del sensor

---

### 3.3 `analizar_gradiente_horizontal(data)`

**Qué hace:** Determina si el ruido es mayor en el lado izquierdo o derecho del sensor.

**Pasos internos:**

```
1. Restar el black level al array completo
   data_corr = data - 600

2. Dividir en mitad izquierda y mitad derecha
   left_half  = data_corr[:, :w//2]   ← todas las filas, columnas 0..w/2
   right_half = data_corr[:, w//2:]   ← todas las filas, columnas w/2..w

3. Calcular media de cada mitad
   left_mean  = promedio de left_half
   right_mean = promedio de right_half
   diff = right_mean - left_mean
         (positivo = derecha más brillante)
         (negativo = izquierda más brillante)

4. Ajuste lineal sobre las medias de cada columna
   → pendiente (slope): ADU por píxel de desplazamiento horizontal
   → R²: qué tan bien explica la línea la variación observada

5. Clasificar:
   |diff| < 0.05 ADU  → "UNIFORME"
   diff > 0           → "DERECHA"
   diff < 0           → "IZQUIERDA"
```

**Devuelve:** Diccionario con:

| Clave | Tipo | Significado |
|---|---|---|
| `left_mean` | float | Media del lado izquierdo (ADU − black) |
| `right_mean` | float | Media del lado derecho (ADU − black) |
| `diff` | float | right_mean − left_mean |
| `abs_diff` | float | Valor absoluto de diff |
| `direction` | str | `"IZQUIERDA"`, `"DERECHA"` o `"UNIFORME"` |
| `slope_adu_per_px` | float | Pendiente del ajuste lineal en ADU/píxel |
| `r_squared` | float | R² del ajuste lineal (0–1) |
| `p_value` | float | Significancia estadística del ajuste |
| `col_means` | array | Media de cada columna del sensor |
| `x` | array | Índices de columna (0, 1, 2 … w-1) |
| `intercept` | float | Intercepto del ajuste lineal |

---

### 3.4 `cargar_frames(entrada, callback_imagen=None)`

**Qué hace:** Carga todos los NEF de una carpeta uno por uno, calcula el gradiente de cada frame individualmente, y al final apila todos en un master dark con sigma-clipping.

**Parámetros:**
- `entrada` → ruta de carpeta o de archivo NEF único
- `callback_imagen` → función opcional que se llama tras cargar cada imagen. Firma: `callback(index, total, filename, grad_dict)`

**Por qué `set()` en el glob:**
```python
paths = sorted(set(
    glob.glob("*.NEF") + glob.glob("*.nef")
))
```
En Windows el sistema de archivos no distingue mayúsculas, por lo que ambos patrones devuelven los mismos archivos. El `set()` elimina los duplicados antes de ordenar.

**Sigma-clipping (k=2.5):**
```
Para cada píxel, comparar su valor en cada frame contra la mediana de todos los frames.
Si el valor se aleja más de 2.5 × desviación estándar → marcarlo como atípico (rechazado).
El master final es el promedio solo de los píxeles aceptados.
```
Esto elimina píxeles contaminados por rayos cósmicos o vibraciones en un frame concreto.

**Devuelve:** `(master, n_frames, paths, rejected_pct, rejected_n, resultados)`

| Valor | Descripción |
|---|---|
| `master` | Array 2D float32 del dark apilado |
| `n_frames` | Número de frames usados |
| `paths` | Lista de rutas procesadas |
| `rejected_pct` | % de píxeles rechazados por sigma-clip |
| `rejected_n` | Número absoluto de píxeles rechazados |
| `resultados` | Lista de dicts `{index, filename, grad}` por imagen |

---

### 3.5 `ajustar_gaussiana(arr, mean_approx, std_approx)`

**Qué hace:** Ajusta una distribución gaussiana al histograma del dark frame de forma robusta.

**Por qué no usar directamente `np.mean` y `np.std`:**  
Los hot pixels tienen valores muy altos que inflarían la media y la desviación estándar. Esta función recorta el array a ±3σ antes de ajustar, ignorando los extremos.

```
1. Calcular ventana central: [mean − 3σ, mean + 3σ]
2. Filtrar solo los píxeles dentro de esa ventana
3. Ajustar gaussiana con scipy.stats.norm.fit (máxima verosimilitud)
4. Devolver (mu, sigma) del ajuste
```

**Devuelve:** `(mu_fit, sigma_fit)` — media y sigma reales del ruido gaussiano

---

### 3.6 `detectar_light_leak(data)`

**Qué hace:** Divide el sensor en una cuadrícula 3×3 y calcula la media de cada zona. Si la diferencia entre la zona más brillante y la más oscura supera 1.5 ADU, se considera un **light leak**.

```
Cuadrícula:
┌──────────┬──────────┬──────────┐
│ sup_izq  │ sup_cen  │ sup_der  │
├──────────┼──────────┼──────────┤
│ med_izq  │ med_cen  │ med_der  │
├──────────┼──────────┼──────────┤
│ inf_izq  │ inf_cen  │ inf_der  │
└──────────┴──────────┴──────────┘
```

**Umbral:** `gradiente > 1.5 ADU` → light leak detectado  
**Devuelve:** `(zonas_dict, gradiente, leak_bool, zona_max)`

---

### 3.7 `perfil_radial(data, n_bins=60)`

**Qué hace:** Calcula cómo varía la señal media desde el centro del sensor hacia los bordes, en 60 anillos concéntricos.

```
1. Calcular la distancia de cada píxel al centro (cx, cy)
2. Normalizar distancias: 0 = centro, 1 = esquina más lejana
3. Dividir en 60 intervalos (bins) de radio
4. Calcular la media de los píxeles en cada intervalo
5. Normalizar dividiendo por el valor del centro (bin 0)
```

Un sensor perfecto daría una línea perfectamente horizontal en 1.0.  
Desviaciones indican **viñeteo de calor** o gradientes radiales.

**Devuelve:** `(r_mid, prof_normalizado)` — centros de bins y perfil normalizado

---

### 3.8 `simular_ideal(shape, mean_medido, sigma_medido)`

**Qué hace:** Genera un dark frame sintético "perfecto" usando los mismos parámetros estadísticos medidos del dark real.

```python
np.random.seed(42)  # Semilla fija → resultado reproducible
return np.random.normal(mean_medido, sigma_medido, shape)
```

Sirve como **referencia de comparación**: si el dark real fuera puramente gaussiano sin ningún defecto, se vería así. La diferencia entre el real y este ideal revela patrones espaciales anómalos.

---

### 3.9 `generar(data, n_frames, nombre_archivo, carpeta_salida, rejected_pct, rejected_n, grad, show_plot)`

**Qué hace:** Calcula todas las métricas y construye el panel diagnóstico de 6 gráficos.

**Parámetros clave:**
- `data` → master dark (array 2D)
- `grad` → dict del gradiente horizontal (de `analizar_gradiente_horizontal`)
- `show_plot` → `True` para mostrar ventana matplotlib, `False` para solo guardar PNG

**Métricas calculadas antes de graficar:**

| Variable | Cálculo | Significado |
|---|---|---|
| `mean, std` | `ajustar_gaussiana(arr)` | Media y ruido gaussiano real |
| `std_m` | `std / √n_frames` | Ruido del master apilado |
| `dark_signal` | `mean - black` | Señal oscura real en ADU |
| `dark_signal_teo` | `dark_current_ref × exp / gain` | Señal oscura teórica |
| `hot_n, hot_pct` | píxeles > `mean + 5σ` | Cantidad y % de hot pixels |
| `cv_row` | `std(medias_filas) / mean × 100` | Variación entre filas (banding H) |
| `cv_col` | `std(medias_columnas) / mean × 100` | Variación entre columnas (banding V) |
| `dev_r` | `std(perfil_real - perfil_ideal)` | Desviación radial |
| `rms_d` | `√mean((real−ideal)²) / rango` | Diferencia global vs ideal |

**Layout de la figura (2 filas × 3 columnas):**

```
┌─────────────────┬──────────────────────┬──────────────────┐
│  [0,0]          │  [0,1] dividido en   │  [0,2]           │
│  Dark Frame     │  ─ Radial Profile    │  Histograma      │
│  (imagen real)  │  ─ Gradiente H L/R   │  normalizado     │
├─────────────────┼──────────────────────┼──────────────────┤
│  [1,0]          │  [1,1]               │  [1,2] dividido  │
│  Histograma     │  DIAGNOSIS           │  ─ Ideal dark    │
│  RAW ADU        │  (texto + veredicto) │  ─ Diferencia    │
└─────────────────┴──────────────────────┴──────────────────┘
```

**Factor de escala `sc = 6`:**  
Las imágenes del sensor (~6000×4000 px) se reducen 6× para visualización (`data[::6, ::6]`). Solo afecta al `imshow`, no a los cálculos.

**Guardado:**  
```python
plt.savefig(os.path.join(carpeta_salida, "dark_diagnostic.png"), dpi=150)
```

---

### 3.10 `main(entrada, show_plot, callback_imagen)`

**Punto de entrada principal.** Orquesta todo el proceso:

```
1. Resolver la ruta de entrada (argumento, parámetro, o carpeta ./dark por defecto)
2. cargar_frames()         → carga NEFs, calcula gradiente por imagen, apila master
3. analizar_gradiente_horizontal(master) → gradiente del master apilado
4. generar()               → construye y guarda el panel diagnóstico
5. return (grad_master, resultados)
```

**Parámetros:**
- `entrada` → ruta de carpeta o NEF (None = usa `./dark` o argumento CLI)
- `show_plot` → mostrar ventana matplotlib (`True`) o solo guardar (`False`)
- `callback_imagen` → función llamada tras cada imagen cargada (usada por la GUI)

---





## 4. `app_gui.py` — Interfaz gráfica

### 4.1 Variables globales

```python
ruta_seleccionada = ""  # Ruta de la carpeta activa
```

Variable global que almacena la ruta elegida por el usuario. Las funciones la leen directamente sin necesidad de pasarla como parámetro.

---

### 4.2 `seleccionar_carpeta()`

Abre el diálogo nativo de Windows para elegir carpeta. Al seleccionar:
1. Guarda la ruta en `ruta_seleccionada`
2. Cuenta los archivos `.nef` en la carpeta
3. Actualiza `label_ruta` con la ruta y el conteo
4. Limpia resultados anteriores del panel

---

### 4.3 `_limpiar_resultados()`

Borra el contenido del panel de texto, el `status_label` y el `gradient_label`. Se llama al cambiar de carpeta o al iniciar un nuevo proceso.

---

### 4.4 `obtener_ultima_imagen()`

Busca archivos `dark_*.png` en la carpeta seleccionada y devuelve el más reciente por fecha de modificación. Se usa para abrir el diagnóstico generado.

---

### 4.5 `_callback_imagen` y `_mostrar_resultado_imagen`

**El problema que resuelven:**  
`master_dark.main()` corre en un hilo secundario. Tkinter no permite modificar widgets desde hilos que no sean el principal — hacerlo causa errores o bloqueos.

**La solución — patrón de dos funciones:**

```
Hilo worker                          Hilo principal (Tkinter)
─────────────────                    ────────────────────────
_callback_imagen()          →        ventana.after(0, _mostrar_resultado_imagen, ...)
  (llamada por master_dark)                    ↓
  Solo agenda la actualización        _mostrar_resultado_imagen()
  en el hilo correcto                   Modifica widgets con seguridad
```

`ventana.after(0, func, *args)` encola `func` para que Tkinter la ejecute en el siguiente ciclo del hilo principal, pasando los argumentos indicados.

**Qué muestra por imagen:**
```
[01/05]  image_20260416_203744.NEF  ←  Mayor ruido en: IZQUIERDA
         Media izquierda: +1.422 ADU   Media derecha: +1.277 ADU   Diferencia (Der-Izq): -0.144 ADU   Ajuste lineal R²: 0.1378
```

Colores por dirección:
- Verde `#22c55e` → UNIFORME
- Ámbar `#f59e0b` → IZQUIERDA o DERECHA

---

### 4.6 `_worker(carpeta_path, resultado_container)`

Función que corre en el **hilo secundario** (`threading.Thread`).

```python
grad_master, resultados = master_dark.main(
    carpeta_path,
    show_plot=False,          # No abrir ventana matplotlib desde el hilo
    callback_imagen=_callback_imagen,  # Notificar por imagen
)
resultado_container["grad_master"] = grad_master
resultado_container["resultados"]  = resultados
resultado_container["error"]       = None
```

`resultado_container` es un dict mutable compartido entre el worker y el hilo principal. El worker escribe los resultados ahí; `_verificar_hilo` los lee cuando el worker termina.

---

### 4.7 `_verificar_hilo(hilo, resultado_container)`

Implementa **polling**: se llama a sí misma cada 200 ms desde el hilo principal usando `ventana.after(200, ...)` hasta que el worker termine.

```
¿Sigue vivo el hilo?
  Sí → ventana.after(200, _verificar_hilo, ...)   ← vuelve a verificar
  No → procesar resultados:
         · Restaurar botones
         · Actualizar status_label
         · Mostrar resultado del gradiente master
         · Abrir imagen en matplotlib
```

**Por qué polling y no join():**  
`hilo.join()` bloquearía el hilo principal de Tkinter, congelando la ventana. El polling con `after()` cede el control a Tkinter entre verificaciones.

---

### 4.8 `_mostrar_en_matplotlib(ruta_img)`

Abre el PNG guardado en una ventana matplotlib desde el hilo principal (seguro):

```python
img = mpimg.imread(ruta_img)   # Leer PNG como array
fig, ax = plt.subplots(figsize=(17, 11))
ax.imshow(img)
ax.axis("off")
plt.show(block=False)          # No bloquear Tkinter
```

`block=False` hace que `plt.show()` devuelva el control inmediatamente, sin esperar a que el usuario cierre la ventana matplotlib.

---

### 4.9 `ejecutar_proceso()`

Función principal del botón "Procesar imágenes". Secuencia:

```
1. Validar que haya carpeta seleccionada
2. Limpiar panel de resultados
3. Deshabilitar botones (evitar doble clic)
4. Mostrar "⏳ Cargando imagen..."
5. Escribir cabecera con leyenda en el panel de texto
6. Crear resultado_container = {grad_master, resultados, error}
7. Crear y lanzar hilo daemon con _worker
8. Iniciar polling: ventana.after(200, _verificar_hilo, ...)
```

**Hilo daemon (`daemon=True`):**  
Si el usuario cierra la ventana antes de que termine el proceso, el hilo se destruye automáticamente junto con la aplicación sin necesidad de manejo explícito.

---

### 4.10 Construcción de la ventana

Los widgets se crean y configuran a nivel de módulo (fuera de funciones). Tkinter los registra internamente y quedan disponibles para todas las funciones como variables globales.

| Widget | Tipo | Función |
|---|---|---|
| `btn_select` | `Button` | Abre diálogo de carpeta |
| `btn_run` | `Button` | Inicia el procesamiento |
| `label_ruta` | `Label` | Muestra la ruta y conteo de NEFs |
| `status_label` | `Label` | Estado: "Cargando…" / "Culminado" / "Error" |
| `texto_resultados` | `ScrolledText` | Panel con resultado por imagen (deshabilitado mientras no procesa) |
| `gradient_label` | `Label` | Resultado del gradiente del master al final |

**Tags de color en `texto_resultados`:**  
Tkinter permite aplicar estilos a regiones de texto mediante tags:
```python
texto_resultados.tag_configure("uniforme",  foreground="#22c55e")  # verde
texto_resultados.tag_configure("izquierda", foreground="#f59e0b")  # ámbar
texto_resultados.tag_configure("derecha",   foreground="#f59e0b")  # ámbar
```
Al insertar texto se especifica el tag: `texto_resultados.insert("end", linea, tag)`

---

## 5. Flujo completo de ejecución

```
Usuario hace clic en "Procesar imágenes"
│
├─ ejecutar_proceso()  [hilo principal]
│    ├─ Deshabilita botones
│    ├─ Muestra "⏳ Cargando imagen..."
│    ├─ Escribe cabecera en panel
│    └─ Lanza hilo worker + inicia polling
│
├─ _worker()  [hilo secundario]  ←──────────────────────────┐
│    └─ master_dark.main()                                   │
│         ├─ cargar_frames()                                 │
│         │    Para cada imagen NEF:                         │
│         │    ├─ _leer_nef()           → array 2D           │
│         │    ├─ analizar_gradiente_horizontal()            │
│         │    └─ callback_imagen()  ──→ ventana.after(0, _mostrar_resultado_imagen)
│         │                                    [hilo principal actualiza widget]
│         ├─ sigma-clipping → master dark
│         ├─ analizar_gradiente_horizontal(master)
│         └─ generar()  → guarda dark_diagnostic.png
│
├─ _verificar_hilo()  [hilo principal, cada 200 ms]
│    ├─ ¿Hilo vivo? → reagendar
│    └─ ¿Terminó? →
│         ├─ Restaura botones
│         ├─ Muestra "✅ Proceso culminado"
│         ├─ Muestra gradiente del master en gradient_label
│         └─ _mostrar_en_matplotlib()  → abre PNG en ventana matplotlib
```

---

## 6. Panel de diagnóstico — los 6 gráficos

### [0,0] Dark Frame
Visualización de la imagen RAW reducida 6×. Escala de grises entre percentil 1% y 90% para maximizar el contraste visible. Debajo indica si hay light leak.

### [0,1a] Radial Profile
Compara el perfil radial del dark real (azul) contra un dark ideal perfectamente plano (naranja). Si el dark real sube hacia los bordes → viñeteo de calor. Si baja → centro más caliente.

### [0,1b] Gradiente Horizontal L vs R
Muestra la media de señal de cada columna del sensor. La zona azul es el lado izquierdo, la ámbar el derecho. La línea roja discontinua es el ajuste lineal que indica la tendencia general.

### [0,2] Histograma normalizado
Distribución del ruido expresada en múltiplos de sigma. La curva naranja es la gaussiana teórica perfecta. La diferencia entre ambas muestra asimetrías, colas largas (skew) o hot pixels.

### [1,0] Histograma RAW ADU
Mismo histograma pero en unidades ADU absolutas. Muestra el black level, la media medida y el umbral de hot pixels. Permite ver si la distribución está centrada correctamente.

### [1,1] Diagnosis
Panel de texto con todas las métricas en verde (dentro del rango esperado) o rojo (fuera de rango). Al final el veredicto: POOR / ACCEPTABLE / GOOD / EXCELLENT.

### [1,2a] Simulated Ideal Dark
Dark sintético generado con `Normal(mu, sigma)` usando los parámetros medidos. Es como se vería el sensor si fuera perfectamente gaussiano.

### [1,2b] Difference: Tu Dark − Ideal
Diferencia normalizada entre el dark real y el ideal. Estructuras visibles indican patrones sistemáticos no gaussianos (banding, viñeteo, manchas).

---

## 7. Criterios de calidad

El veredicto final suma puntos por cada métrica dentro del rango esperado:

| Métrica | Condición OK | Referencia |
|---|---|---|
| Sigma (ruido) | `sigma ≤ 2.74 × 1.5 = 4.11 ADU` | DxOMark D5600 ISO 200 |
| Banding filas | `CV_filas < 0.2%` | Variación entre medias de filas |
| Banding columnas | `CV_columnas < 0.2%` | Variación entre medias de columnas |
| Hot pixels | `hot_pct < 0.5%` | Píxeles > media + 5σ |
| Ruido master | `std_master < 1.0 ADU` | Ruido del promedio apilado |
| Light leak | No detectado | Delta zonas < 1.5 ADU |

| Puntos OK | Veredicto |
|---|---|
| 0 – 1 | POOR |
| 2 | ACCEPTABLE |
| 3 – 4 | GOOD |
| 5 – 6 | EXCELLENT |
