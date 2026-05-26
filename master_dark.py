"""
Dark Frame — Diagnostic Panels  v2
Layout 2 × 3:
  [0,0] imagen dark          [0,1] perfil radial + gradientes H y V   [0,2] hist comparación + diferencia
  [1,0] histograma ADU       [1,1] diagnóstico texto                   [1,2] ideal + diferencia espacial
"""

import sys
import os
import glob
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy import stats
import rawpy

warnings.filterwarnings("ignore")

# ── Parámetros D5600 ISO 200 ──────────────────────────────────────────────
CAM = dict(
    black=600,
    white=16383,
    iso=200,
    exp=10.0,
    read_noise_ref=2.74,
    dark_current_ref=0.02,
    gain=0.977,
)


# ── Carga individual ──────────────────────────────────────────────────────


def _leer_nef(path):
    with rawpy.imread(path) as r:
        return r.raw_image_visible.astype(np.float32).copy()


def _leer_tiff(path):
    """
    Lee un TIFF y lo devuelve como array float32 (H, W).

    Soporta:
      • TIFFs 8/16-bit monocromos (darks simulados de `crear_dark_simulado.py`)
      • TIFFs 32-bit float RGB exportados por PixInsight, Siril, etc.
      • TIFFs multi-canal en general (promedia los canales para obtener mono)

    Intenta primero `tifffile` (mucho más robusto para TIFFs científicos) y
    cae a Pillow como respaldo. Si la imagen tiene canales, los promedia.
    """
    arr = None
    try:
        import tifffile
        arr = tifffile.imread(path)
    except ImportError:
        from PIL import Image
        with Image.open(path) as im:
            if im.mode not in ("I;16", "I", "L", "F"):
                im = im.convert("I;16")
            arr = np.array(im)

    arr = np.asarray(arr, dtype=np.float32)
    # Reducir a 2D si trae canales (p. ej. (H, W, 3) → promedio de RGB)
    if arr.ndim == 3:
        # Eje de canales suele ser el menor; promedia ese
        ch_axis = int(np.argmin(arr.shape))
        arr = arr.mean(axis=ch_axis)
    elif arr.ndim > 3:
        while arr.ndim > 2:
            arr = arr.mean(axis=0)
    return arr


def _leer_fits(path):
    """
    Lee un archivo FITS (.fit / .fits) y lo devuelve como array float32 (H, W).

    Toma la primera HDU que contenga datos de imagen. Si el archivo es 3D
    (p. ej. cubo de bias/dark con varios planos), promedia el eje 0 para
    obtener una imagen 2D consistente con el resto del pipeline.
    """
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdul:
        data = None
        for hdu in hdul:
            if hdu.data is not None and hasattr(hdu.data, "shape"):
                data = hdu.data
                break
        if data is None:
            raise ValueError(f"FITS sin datos de imagen: {path}")

    arr = np.asarray(data, dtype=np.float32)
    # Reducir a 2D si el FITS tiene canales / cubo
    while arr.ndim > 2:
        arr = arr.mean(axis=0)
    return arr


def _leer_frame(path):
    """Selecciona el lector adecuado según la extensión del archivo."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return _leer_tiff(path)
    if ext in (".fit", ".fits"):
        return _leer_fits(path)
    return _leer_nef(path)


# ── Gradiente horizontal (izquierda → derecha) ────────────────────────────


def analizar_gradiente_horizontal(data):
    """Detecta si la señal crece de izquierda a derecha."""
    h, w = data.shape
    d = data.astype(np.float64) - CAM["black"]
    left_mean  = float(np.mean(d[:, : w // 2]))
    right_mean = float(np.mean(d[:, w // 2 :]))
    diff = right_mean - left_mean          # positivo → derecha más brillante
    col_means = np.mean(d, axis=0)
    x = np.arange(w, dtype=np.float64)
    slope, intercept, r_val, p_val, _ = stats.linregress(x, col_means)
    THRESHOLD = 0.05
    direction = (
        "UNIFORME" if abs(diff) < THRESHOLD
        else ("DERECHA" if diff > 0 else "IZQUIERDA")
    )
    return dict(
        left_mean=left_mean, right_mean=right_mean, diff=diff,
        abs_diff=abs(diff), direction=direction,
        slope_adu_per_px=float(slope), r_squared=float(r_val ** 2),
        p_value=float(p_val), col_means=col_means, x=x,
        intercept=float(intercept),
    )


# ── Gradiente vertical (arriba → abajo) ───────────────────────────────────


def analizar_gradiente_vertical(data):
    """Detecta si la señal crece de arriba a abajo del sensor."""
    h, w = data.shape
    d = data.astype(np.float64) - CAM["black"]
    top_mean    = float(np.mean(d[: h // 2, :]))
    bottom_mean = float(np.mean(d[h // 2 :, :]))
    diff = bottom_mean - top_mean          # positivo → abajo más brillante
    row_means = np.mean(d, axis=1)
    y = np.arange(h, dtype=np.float64)
    slope, intercept, r_val, p_val, _ = stats.linregress(y, row_means)
    THRESHOLD = 0.05
    direction = (
        "UNIFORME" if abs(diff) < THRESHOLD
        else ("ABAJO" if diff > 0 else "ARRIBA")
    )
    return dict(
        top_mean=top_mean, bottom_mean=bottom_mean, diff=diff,
        abs_diff=abs(diff), direction=direction,
        slope_adu_per_px=float(slope), r_squared=float(r_val ** 2),
        p_value=float(p_val), row_means=row_means, y=y,
        intercept=float(intercept),
    )


# ── Carga secuencial con callback por imagen ──────────────────────────────


def cargar_frames(entrada, callback_imagen=None):
    """
    Carga los NEF uno a uno, calcula gradientes H y V de cada frame y llama
    callback_imagen(index, total, filename, grad_h, grad_v) tras cada carga.

    Retorna:
        master         -- array float32 del master dark
        n_frames       -- número de frames apilados
        paths          -- lista de rutas procesadas
        rejected_pct   -- porcentaje de píxeles rechazados por sigma-clip
        rejected_n     -- número absoluto de píxeles rechazados
        resultados     -- lista de dicts con gradientes por imagen
    """
    if os.path.isdir(entrada):
        paths = sorted(set(
            glob.glob(os.path.join(entrada, "*.NEF"))
            + glob.glob(os.path.join(entrada, "*.nef"))
            + glob.glob(os.path.join(entrada, "*.TIF"))
            + glob.glob(os.path.join(entrada, "*.tif"))
            + glob.glob(os.path.join(entrada, "*.TIFF"))
            + glob.glob(os.path.join(entrada, "*.tiff"))
            + glob.glob(os.path.join(entrada, "*.FIT"))
            + glob.glob(os.path.join(entrada, "*.fit"))
            + glob.glob(os.path.join(entrada, "*.FITS"))
            + glob.glob(os.path.join(entrada, "*.fits"))
        ))
    else:
        paths = [entrada]

    if not paths:
        print("No se encontraron archivos NEF/TIFF/FITS.")
        sys.exit(1)

    n = len(paths)
    print(f"  Cargando {n} frame(s)...")

    stack      = []
    resultados = []

    for i, path in enumerate(paths):
        frame = _leer_frame(path)
        print(f"    [{i + 1}/{n}] {os.path.basename(path)}")

        grad_h = analizar_gradiente_horizontal(frame)
        grad_v = analizar_gradiente_vertical(frame)
        resultados.append(dict(
            index=i + 1,
            filename=os.path.basename(path),
            grad=grad_h,
            grad_v=grad_v,
        ))

        if callback_imagen:
            callback_imagen(i + 1, n, os.path.basename(path), grad_h, grad_v)

        stack.append(frame)

    if len(stack) == 1:
        return stack[0], 1, paths, 0.0, 0, resultados

    # Sigma-clipping para master
    cube = np.stack(stack, axis=0)
    med  = np.median(cube, axis=0)
    std  = np.std(cube, axis=0) + 1e-6
    mask = np.abs(cube - med) < 2.5 * std

    rejected_n   = int(np.sum(~mask))
    rejected_pct = rejected_n / mask.size * 100

    master = np.where(mask, cube, np.nan)
    master = np.nanmean(master, axis=0).astype(np.float32)
    print(f"  Sigma-clip k=2.5 → rechazados {rejected_n:,} px ({rejected_pct:.3f}%)")
    return master, len(stack), paths, rejected_pct, rejected_n, resultados


# ── Ajuste gaussiano robusto ──────────────────────────────────────────────


def ajustar_gaussiana(arr, mean_approx, std_approx):
    lo   = mean_approx - 3.0 * std_approx
    hi   = mean_approx + 3.0 * std_approx
    core = arr[(arr >= lo) & (arr <= hi)]
    if len(core) < 1000:
        core = arr
    mu_fit, sigma_fit = stats.norm.fit(core)
    # Piso minimo de sigma: para darks perfectamente constantes (test/sim),
    # sigma=0 rompe el test KS, el histograma de diferencias y el calculo
    # del threshold de hot pixels. Un floor de 1e-3 ADU es despreciable
    # frente al read noise real (~2.7 ADU) y mantiene los calculos estables.
    return float(mu_fit), max(float(sigma_fit), 1e-3)


# ── Detección de light leak ───────────────────────────────────────────────


def detectar_light_leak(data):
    h, w  = data.shape
    zonas = {}
    vals  = []
    for i, yi in enumerate(["sup", "med", "inf"]):
        for j, xj in enumerate(["izq", "cen", "der"]):
            y0, y1 = i * h // 3, (i + 1) * h // 3
            x0, x1 = j * w // 3, (j + 1) * w // 3
            m = float(np.mean(data[y0:y1, x0:x1]))
            zonas[f"{yi}_{xj}"] = m
            vals.append(m)
    gradiente = max(vals) - min(vals)
    leak      = gradiente > 1.5
    return zonas, gradiente, leak, max(zonas, key=zonas.get)


# ── Perfil radial vectorizado ─────────────────────────────────────────────


def perfil_radial(data, n_bins=60):
    """
    Perfil radial vectorizado desde el centro hasta la esquina más lejana.

    Usa np.bincount (sin bucles explícitos). Retorna también la desviación
    estándar por anillo, útil para dibujar bandas de incertidumbre.

    Returns
    -------
    r_mid   : array (n_bins,)  radio normalizado del centro de cada bin (0..1)
    means_n : array (n_bins,)  señal media normalizada (bin[0] = 1.0)
    sigma_n : array (n_bins,)  sigma por bin, normalizado por el mismo factor
    """
    h, w = data.shape
    cy, cx = h // 2, w // 2

    # Distancia euclidiana al centro para cada píxel (float64)
    Y, X = np.ogrid[:h, :w]
    R = np.hypot(
        (X - cx).astype(np.float64),
        (Y - cy).astype(np.float64),
    )
    # R_max = distancia del centro a la esquina más lejana
    R_max = np.hypot(cx, cy)
    r_norm = np.clip(R / R_max, 0.0, 1.0)

    # Índice de bin para cada píxel (vectorizado, sin bucle)
    bin_idx = np.minimum(
        (r_norm * n_bins).astype(np.int32), n_bins - 1
    ).ravel()
    flat = data.ravel().astype(np.float64)

    counts  = np.bincount(bin_idx, minlength=n_bins)
    sums    = np.bincount(bin_idx, weights=flat,        minlength=n_bins)
    sums_sq = np.bincount(bin_idx, weights=flat ** 2,   minlength=n_bins)

    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / counts, 0.0)
        # Varianza muestral por bin
        var = np.where(
            counts > 1,
            (sums_sq - sums ** 2 / np.maximum(counts, 1))
            / np.maximum(counts - 1, 1),
            0.0,
        )
        sigma = np.sqrt(np.maximum(var, 0.0))

    r_mid = (np.arange(n_bins) + 0.5) / n_bins
    p0    = means[0] if means[0] > 0 else 1.0
    return r_mid, means / p0, sigma / p0


# ── Imagen ideal simulada ─────────────────────────────────────────────────


def simular_ideal(shape, mean_medido, sigma_medido):
    np.random.seed(42)
    return np.random.normal(mean_medido, sigma_medido, shape).astype(np.float32)


# ── Perfiles direccionales desde el centro ────────────────────────────────


def perfiles_direccionales(data, smooth_frac=0.03):
    """
    Extrae los perfiles de intensidad que pasan exactamente por el centro.

    Perfil horizontal → banda central de ±50 filas (izquierda → centro → derecha).
    Perfil vertical   → banda central de ±50 columnas (arriba → centro → abajo).

    Ambos perfiles muestran la variación real píxel a píxel (ruidosa) más
    una tendencia suavizada con media deslizante, para separar el ruido de
    la señal de baja frecuencia (gradiente, viñeteo).

    La posición se normaliza a [-1, +1] con 0 en el centro:
      -1 = borde izquierdo / borde superior
       0 = centro
      +1 = borde derecho  / borde inferior

    Parameters
    ----------
    data        : array 2-D float  (imagen raw)
    smooth_frac : fracción del tamaño del eje usada como ventana de suavizado
                  (default 0.03 ≈ 3 %, da ~180 px en un sensor de 6000 px)

    Returns
    -------
    x_h      : posición normalizada H  (array de longitud w)
    raw_h    : intensidad − black  banda central  (101 filas promediadas)
    trend_h  : tendencia suavizada banda central
    x_v      : posición normalizada V  (array de longitud h)
    raw_v    : intensidad − black  banda central  (101 columnas promediadas)
    trend_v  : tendencia suavizada banda central
    """
    from scipy.ndimage import uniform_filter1d

    h, w   = data.shape
    cy, cx = h // 2, w // 2
    black  = CAM["black"]

    # ── Perfil horizontal: banda central, izquierda → derecha ────────────
    # Promedia una banda de ±BAND filas alrededor del centro (101 filas en
    # total). Reduce el sigma del trend de ~0.20 ADU a ~0.02 ADU → la línea
    # de tendencia se ve recta en darks uniformes, pero sigue mostrando
    # gradientes/light leak reales porque sigue siendo un corte centrado.
    BAND = 50
    y0   = max(0, cy - BAND)
    y1   = min(h, cy + BAND + 1)
    x0   = max(0, cx - BAND)
    x1   = min(w, cx + BAND + 1)

    raw_h = data[y0:y1, :].mean(axis=0).astype(np.float64) - black
    x_h   = (np.arange(w) - cx) / max(cx, 1)          # -1 … 0 … +1

    # ── Perfil vertical: banda central, arriba → abajo ──────────────────
    raw_v = data[:, x0:x1].mean(axis=1).astype(np.float64) - black
    x_v   = (np.arange(h) - cy) / max(cy, 1)          # -1 … 0 … +1

    # Ventana de suavizado adaptada al tamaño del sensor
    win_h = max(11, int(w * smooth_frac) | 1)          # impar
    win_v = max(11, int(h * smooth_frac) | 1)

    trend_h = uniform_filter1d(raw_h, size=win_h)
    trend_v = uniform_filter1d(raw_v, size=win_v)

    return x_h, raw_h, trend_h, x_v, raw_v, trend_v


# ── Figura principal ──────────────────────────────────────────────────────


def generar(
    data,
    n_frames,
    nombre_archivo,
    carpeta_salida,
    rejected_pct=0.0,
    rejected_n=0,
    grad=None,
    grad_v=None,
    show_plot=True,
):
    black, white = CAM["black"], CAM["white"]
    arr = data.flatten()

    mean_pre = float(np.mean(arr))
    std_pre  = float(
        np.std(arr[(arr > np.percentile(arr, 5)) & (arr < np.percentile(arr, 95))])
    )
    mean, std = ajustar_gaussiana(arr, mean_pre, std_pre)
    std_m = std / np.sqrt(n_frames)
    ideal = simular_ideal(data.shape, mean, std)

    dark_signal     = mean - black
    dark_signal_teo = CAM["dark_current_ref"] * CAM["exp"] / CAM["gain"]

    hot_thr = mean + 5.0 * std
    hot_n   = int(np.sum(arr > hot_thr))
    hot_pct = hot_n / arr.size * 100

    row_m  = np.mean(data, axis=1)
    col_m  = np.mean(data, axis=0)
    cv_row = np.std(row_m) / np.mean(row_m) * 100
    cv_col = np.std(col_m) / np.mean(col_m) * 100

    # Perfil radial vectorizado (con banda de sigma)
    r_mid, prof_real, prof_real_std = perfil_radial(data)
    _,     prof_ideal_rad, _        = perfil_radial(ideal)
    dev_r = float(np.std(prof_real - prof_ideal_rad))

    _, gradiente, leak, zona_max = detectar_light_leak(data)

    diff_img = (data - ideal) / (white - black)
    rms_d    = float(np.sqrt(np.mean(diff_img ** 2)))

    sk = float(stats.skew(arr))
    ku = float(stats.kurtosis(arr))

    # Calcular gradientes del master si no vienen dados
    if grad is None:
        grad = analizar_gradiente_horizontal(data)
    if grad_v is None:
        grad_v = analizar_gradiente_vertical(data)

    # Perfiles direccionales desde el centro
    x_h, raw_h, trend_h, x_v, raw_v, trend_v = perfiles_direccionales(data)

    # ── Test KS (submuestra para velocidad en sensores grandes) ──────────
    step              = max(1, len(arr) // 50_000)
    sub               = arr[::step]
    ks_stat, ks_pval  = stats.kstest(
        sub, lambda x: stats.norm.cdf(x, loc=mean, scale=std)
    )

    # ── Histogramas ───────────────────────────────────────────────────────
    adu_lo_raw = max(int(mean - 6 * std) - 1, 0)
    adu_hi_raw = min(int(mean + 6 * std) + 2, white)
    bins_raw   = np.arange(adu_lo_raw - 0.5, adu_hi_raw + 1.5, 1.0)
    cnt_raw, e_raw = np.histogram(arr, bins=bins_raw)
    cx_raw      = (e_raw[:-1] + e_raw[1:]) / 2
    x_gauss_adu = np.linspace(adu_lo_raw, adu_hi_raw, 600)
    gauss_adu   = cnt_raw.max() * np.exp(-0.5 * ((x_gauss_adu - mean) / std) ** 2)
    peak_adu    = cx_raw[np.argmax(cnt_raw)]

    # Dominio sigma (histograma normalizado)
    cx_sigma  = (cx_raw - mean) / std
    cnt_norm  = cnt_raw / cnt_raw.max()
    x_g       = np.linspace(-6, 20, 800)
    gauss_teo = np.exp(-0.5 * x_g ** 2)

    # Diferencia de histogramas (real − ideal) en dominio ADU
    n_diff_bins = 120
    bins_diff   = np.linspace(mean - 5 * std, mean + 5 * std, n_diff_bins + 1)
    cnt_real_d, _  = np.histogram(arr,            bins=bins_diff, density=True)
    cnt_ideal_d, _ = np.histogram(ideal.ravel(),  bins=bins_diff, density=True)
    cx_diff    = (bins_diff[:-1] + bins_diff[1:]) / 2
    diff_hist  = cnt_real_d - cnt_ideal_d
    rms_hist   = float(np.sqrt(np.mean(diff_hist ** 2)))

    sat_pct = float(np.sum(arr >= white * 0.95) / arr.size * 100)

    # ── LAYOUT 2 × 3 ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 11), facecolor="white")

    title_str = (
        f"Real DARK FRAME — Diagnostic Panels  ({os.path.basename(nombre_archivo)})\n"
        f"ISO {CAM['iso']}  {CAM['exp']}s  Nikon D5600  14-bit RAW"
        + (f"  (apilado {n_frames} frames, sigma-clip k=2.5)" if n_frames > 1 else "")
    )
    fig.suptitle(title_str, fontsize=11, fontweight="bold", color="#1a1a2e", y=0.99)

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.52, wspace=0.32,
        left=0.05, right=0.97, top=0.91, bottom=0.07,
    )

    sc = 6  # paso de submuestreo para imshow

    # ── [0,0] Dark Frame ──────────────────────────────────────────────────
    ax00 = fig.add_subplot(gs[0, 0])
    img_s = data[::sc, ::sc]
    vlo, vhi = np.percentile(img_s, [1, 90])
    im00 = ax00.imshow(img_s, cmap="gray", vmin=vlo, vmax=vhi, aspect="auto")
    plt.colorbar(im00, ax=ax00, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)
    ax00.axis("off")
    ax00.set_title("Dark Frame (tu imagen)", fontsize=9, color="#1a1a2e", pad=4)
    leak_txt = (
        f"Light leak detectado (delta={gradiente:.2f} ADU, zona {zona_max})"
        if leak
        else f"Sin light leak  (delta={gradiente:.2f} ADU)"
    )
    ax00.text(
        0.5, -0.06, leak_txt, transform=ax00.transAxes,
        ha="center", fontsize=7, style="italic",
        color="#c04000" if leak else "#2a7a4a",
    )

    # ── [0,1] Tres análisis apilados: Radial + Gradientes + Perfiles ─────
    #
    #   gs01[0, :]  → Perfil Radial        (fila 0, ambas columnas)
    #   gs01[1, 0]  → Gradiente H (medias columnas, L→R)
    #   gs01[1, 1]  → Gradiente V (medias filas,    T→B)
    #   gs01[2, 0]  → Perfil H fila central (señal real izq→der)
    #   gs01[2, 1]  → Perfil V col central  (señal real arr→abj)
    #
    gs01 = GridSpecFromSubplotSpec(
        3, 2, subplot_spec=gs[0, 1],
        hspace=1.05, wspace=0.52,
        height_ratios=[1.6, 1, 1],
    )

    # ── Perfil Radial ─────────────────────────────────────────────────────
    # Análisis CIRCULAR: promedio de intensidad por anillo radial.
    # X = radio normalizado (0=centro, 1=esquina más lejana).
    # Y = intensidad media de todos los píxeles a esa distancia.
    # La banda gris muestra la dispersión (σ) dentro de cada anillo.
    ax_rad = fig.add_subplot(gs01[0, :])
    ax_rad.fill_between(
        r_mid,
        prof_real - prof_real_std,
        prof_real + prof_real_std,
        color="#2060c0", alpha=0.15, label="Banda ±σ real",
    )
    ax_rad.plot(r_mid, prof_ideal_rad, "--", color="#e08020", lw=1.5, label="Ideal (uniforme)")
    ax_rad.plot(r_mid, prof_real,      "-",  color="#2060c0", lw=1.3, label="Tu dark", alpha=0.9)
    ax_rad.axhline(1.0, color="#aaa", lw=0.6, ls=":")
    ax_rad.set_xlabel("Radio normalizado  (0 = centro · 1 = esquina)", fontsize=7)
    ax_rad.set_ylabel("Intensidad media (norm.)", fontsize=7)
    ax_rad.set_title("Perfil Radial — variación circular desde el centro", fontsize=8, color="#1a1a2e", pad=3)
    ax_rad.legend(fontsize=6, framealpha=0.9)
    ax_rad.tick_params(labelsize=6)
    ax_rad.text(
        0.5, 0.05,
        f"Desv. radial vs ideal: σ = {dev_r:.4f}",
        transform=ax_rad.transAxes, ha="center", va="bottom", fontsize=6, color="#444",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.80, ec="#ccc", lw=0.5),
    )

    # ── Gradiente Horizontal (media por columna, imagen completa) ─────────
    # Promedia TODAS las filas en cada columna → curva suave que revela
    # si la señal crece de izquierda a derecha en el sensor completo.
    # Diferente del perfil de fila central: aquí no hay ruido píxel a píxel.
    dc = "#dc2626" if grad["direction"]   != "UNIFORME" else "#2a7a4a"
    vc = "#dc2626" if grad_v["direction"] != "UNIFORME" else "#2a7a4a"

    # ── Gradiente H (gs01[1,0]) ────────────────────────────────────────────
    # Métricas en el TÍTULO (2 líneas), fuera del área de datos.
    # Sin ax.text() dentro del gráfico. Leyenda: sólo la línea de tendencia.
    ax_gh = fig.add_subplot(gs01[1, 0])
    col_m_corr = grad["col_means"]
    x_px       = grad["x"]
    fit_h      = grad["slope_adu_per_px"] * x_px + grad["intercept"]
    w_half     = len(col_m_corr) // 2
    ax_gh.fill_between(x_px[:w_half], col_m_corr[:w_half], alpha=0.25, color="#3b82f6")
    ax_gh.fill_between(x_px[w_half:], col_m_corr[w_half:], alpha=0.25, color="#f59e0b")
    ax_gh.plot(x_px, col_m_corr, color="#334155", lw=0.6, alpha=0.4)
    ax_gh.plot(x_px, fit_h, "--", color="#dc2626", lw=1.2,
               label=f"tend. {grad['slope_adu_per_px']:+.4f} ADU/px")
    ax_gh.axvline(w_half, color="#999", lw=0.6, ls=":")
    ax_gh.set_ylabel("Media ADU − black", fontsize=6)
    ax_gh.set_xlabel("Columna (px)", fontsize=6, labelpad=3)
    ax_gh.set_title(
        f"Gradiente H  L→R\n"
        f"{grad['direction']}   Δ={grad['diff']:+.3f} ADU   R²={grad['r_squared']:.3f}",
        fontsize=6, color=dc, pad=3, linespacing=1.5,
    )
    ax_gh.tick_params(labelsize=5.5)
    # Leyenda fuera del área de datos: debajo del xlabel
    ax_gh.legend(
        fontsize=5, framealpha=0.85, borderpad=0.4,
        loc="upper center", bbox_to_anchor=(0.5, -0.45),
    )

    # ── Gradiente V (gs01[1,1]) ────────────────────────────────────────────
    ax_gv = fig.add_subplot(gs01[1, 1])
    row_m_corr = grad_v["row_means"]
    y_px       = grad_v["y"]
    fit_v      = grad_v["slope_adu_per_px"] * y_px + grad_v["intercept"]
    h_half     = len(row_m_corr) // 2
    ax_gv.fill_betweenx(y_px[:h_half], row_m_corr[:h_half], alpha=0.25, color="#3b82f6")
    ax_gv.fill_betweenx(y_px[h_half:], row_m_corr[h_half:], alpha=0.25, color="#f59e0b")
    ax_gv.plot(row_m_corr, y_px, color="#334155", lw=0.6, alpha=0.4)
    ax_gv.plot(fit_v, y_px, "--", color="#dc2626", lw=1.2,
               label=f"tend. {grad_v['slope_adu_per_px']:+.4f} ADU/px")
    ax_gv.axhline(h_half, color="#999", lw=0.6, ls=":")
    ax_gv.invert_yaxis()
    ax_gv.set_ylabel("Fila (px)", fontsize=6)
    ax_gv.set_xlabel("Media ADU − black", fontsize=6, labelpad=3)
    ax_gv.set_title(
        f"Gradiente V  T→B\n"
        f"{grad_v['direction']}   Δ={grad_v['diff']:+.3f} ADU   R²={grad_v['r_squared']:.3f}",
        fontsize=6, color=vc, pad=3, linespacing=1.5,
    )
    ax_gv.tick_params(labelsize=5.5)
    # Leyenda fuera del área de datos: debajo del xlabel
    ax_gv.legend(
        fontsize=5, framealpha=0.85, borderpad=0.4,
        loc="upper center", bbox_to_anchor=(0.5, -0.45),
    )

    # ── Perfil H fila central (gs01[2,0]) ─────────────────────────────────
    # Métricas (Izq / Der / Δ) en el XLABEL, fuera del área de datos.
    # Sin ax.text() dentro del gráfico.
    ax_ph = fig.add_subplot(gs01[2, 0])
    mask_izq = x_h <= 0
    mask_der = x_h >  0
    ax_ph.fill_between(x_h[mask_izq], trend_h[mask_izq], alpha=0.18, color="#3b82f6")
    ax_ph.fill_between(x_h[mask_der], trend_h[mask_der], alpha=0.18, color="#f59e0b")
    # Sólo tendencia suavizada (sin la línea raw): un dark uniforme se ve plano
    ax_ph.plot(x_h, trend_h, color="#2060c0", lw=1.4, label="Tendencia")
    ax_ph.axvline(0, color="#888", lw=0.8, ls="--", alpha=0.6)
    mean_izq = float(np.mean(trend_h[mask_izq]))
    mean_der = float(np.mean(trend_h[mask_der]))
    dc2 = "#dc2626" if abs(mean_der - mean_izq) > 0.05 else "#2a7a4a"
    # ylim adaptativo: dark uniforme → trend casi plano dentro de ±2 ADU
    # dark con gradiente → ventana se expande automáticamente
    trend_h_mean = float(np.mean(trend_h))
    trend_h_amp  = float(np.max(np.abs(trend_h - trend_h_mean)))
    half_h       = max(2.0, trend_h_amp * 1.5)
    ax_ph.set_ylim(trend_h_mean - half_h, trend_h_mean + half_h)
    ax_ph.set_ylabel("ADU − black", fontsize=6)
    # Métricas en xlabel (2 líneas): posición arriba, valores abajo
    ax_ph.set_xlabel(
        f"−1=izq · 0=centro · +1=der\n"
        f"Izq={mean_izq:.2f}  Der={mean_der:.2f}  Δ={mean_der - mean_izq:+.2f} ADU",
        fontsize=5.5, color=dc2, labelpad=4, linespacing=1.6,
    )
    ax_ph.set_title("Perfil H — banda central", fontsize=7, color="#1a1a2e", pad=3)
    ax_ph.tick_params(labelsize=5.5)
    # Leyenda fuera del área de datos: debajo del xlabel
    ax_ph.legend(
        fontsize=5, framealpha=0.85, borderpad=0.4,
        loc="upper center", bbox_to_anchor=(0.5, -0.55),
    )

    # ── Perfil V columna central (gs01[2,1]) ──────────────────────────────
    ax_pv = fig.add_subplot(gs01[2, 1])
    mask_top = x_v <= 0
    mask_bot = x_v >  0
    ax_pv.fill_betweenx(x_v[mask_top], trend_v[mask_top], alpha=0.18, color="#3b82f6")
    ax_pv.fill_betweenx(x_v[mask_bot], trend_v[mask_bot], alpha=0.18, color="#f59e0b")
    # Sólo tendencia suavizada (sin la línea raw): un dark uniforme se ve plano
    ax_pv.plot(trend_v, x_v, color="#2060c0", lw=1.4, label="Tendencia")
    ax_pv.axhline(0, color="#888", lw=0.8, ls="--", alpha=0.6)
    ax_pv.invert_yaxis()
    mean_top = float(np.mean(trend_v[mask_top]))
    mean_bot = float(np.mean(trend_v[mask_bot]))
    vc2 = "#dc2626" if abs(mean_bot - mean_top) > 0.05 else "#2a7a4a"
    # xlim adaptativo: ADU está en el eje X aquí (perfil vertical)
    trend_v_mean = float(np.mean(trend_v))
    trend_v_amp  = float(np.max(np.abs(trend_v - trend_v_mean)))
    half_v       = max(2.0, trend_v_amp * 1.5)
    ax_pv.set_xlim(trend_v_mean - half_v, trend_v_mean + half_v)
    ax_pv.set_ylabel("Posición (−1=arr · 0=ctr · +1=abj)", fontsize=6)
    ax_pv.set_xlabel(
        f"ADU − black\n"
        f"Top={mean_top:.2f}  Bot={mean_bot:.2f}  Δ={mean_bot - mean_top:+.2f} ADU",
        fontsize=5.5, color=vc2, labelpad=4, linespacing=1.6,
    )
    ax_pv.set_title("Perfil V — banda central", fontsize=7, color="#1a1a2e", pad=3)
    ax_pv.tick_params(labelsize=5.5)
    # Leyenda fuera del área de datos: debajo del xlabel
    ax_pv.legend(
        fontsize=5, framealpha=0.85, borderpad=0.4,
        loc="upper center", bbox_to_anchor=(0.5, -0.55),
    )

    # ── [0,2] Histograma comparación (arriba) + diferencia (abajo) ────────
    #
    #  gs02[0] → superposición real vs gaussiana ideal + KS test
    #  gs02[1] → diferencia puntual real − ideal (barras)
    #
    gs02 = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0, 2],
        hspace=0.68, height_ratios=[1.6, 1],
    )

    # Superposición normalizada — escala logarítmica para ver colas y hot px
    ax_hc = fig.add_subplot(gs02[0])
    # Evitar log(0): clampear a mínimo representable
    cnt_norm_log  = np.maximum(cnt_norm,  1e-6)
    gauss_teo_log = np.maximum(gauss_teo, 1e-6)
    gauss_interp  = np.maximum(np.interp(cx_sigma, x_g, gauss_teo), 1e-6)
    ax_hc.fill_between(
        cx_sigma, cnt_norm_log, gauss_interp,
        where=(cnt_norm_log > gauss_interp), color="#2060c0", alpha=0.25, label="Exceso real",
    )
    ax_hc.fill_between(
        cx_sigma, cnt_norm_log, gauss_interp,
        where=(cnt_norm_log <= gauss_interp), color="#e08020", alpha=0.25, label="Déficit real",
    )
    ax_hc.plot(x_g,      gauss_teo_log, "--", color="#e08020", lw=1.5, label="Gaussiana ideal")
    ax_hc.plot(cx_sigma, cnt_norm_log,  "-",  color="#2060c0", lw=1.3, label="Tu dark", alpha=0.9)
    ax_hc.axvline(0, color="#888", lw=0.7, ls=":")
    ax_hc.axvline(5, color="#c04000", lw=0.9, ls=":", alpha=0.7, label="5σ hot px")
    ax_hc.set_xlabel("(ADU − media) / sigma", fontsize=7)
    ax_hc.set_ylabel("Densidad  (escala log)", fontsize=7)
    ax_hc.set_title("Histograma normalizado vs Gaussiana ideal  [log]", fontsize=8, color="#1a1a2e", pad=3)
    ax_hc.set_xlim(-6, 20)
    ax_hc.set_yscale("log")
    ax_hc.set_ylim(1e-5, 2.0)
    ax_hc.legend(fontsize=6, framealpha=0.9, ncol=2)
    ax_hc.tick_params(labelsize=6)
    ks_color = "#2a7a4a" if ks_pval > 0.05 else "#c04000"
    ax_hc.text(
        0.5, 0.96,
        f"KS  D={ks_stat:.4f}   p={ks_pval:.2e}   "
        f"{'gaussiano ✓' if ks_pval > 0.05 else 'no gaussiano ✗'}   "
        f"sk={sk:.3f}   ku={ku:.3f}",
        transform=ax_hc.transAxes, ha="center", va="top", fontsize=6, color=ks_color,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85, ec=ks_color, lw=0.5),
    )

    # Diferencia de histogramas ─────────────────────────────────────────
    ax_hd = fig.add_subplot(gs02[1])
    bar_colors = np.where(diff_hist >= 0, "#2060c0", "#e08020")
    ax_hd.bar(
        cx_diff, diff_hist,
        width=np.diff(bins_diff)[0],
        color=bar_colors, alpha=0.75,
    )
    ax_hd.axhline(0, color="#333", lw=0.8)
    ax_hd.set_xlabel("ADU", fontsize=6)
    ax_hd.set_ylabel("Real − Ideal  (densidad)", fontsize=6)
    ax_hd.set_title(
        f"Diferencia histogramas  RMS = {rms_hist:.5f}",
        fontsize=7.5, color="#1a1a2e", pad=2,
    )
    ax_hd.tick_params(labelsize=5.5)
    ax_hd.text(
        0.98, 0.96, "azul = exceso real · naranja = déficit real",
        transform=ax_hd.transAxes, ha="right", va="top", fontsize=5.5, color="#555",
    )

    # ── [1,0] Histograma RAW ADU ──────────────────────────────────────────
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.bar(cx_raw, cnt_raw, width=1.0, color="#2060c0", alpha=0.5, label="Conteo píxeles")
    ax10.plot(
        x_gauss_adu, gauss_adu, "-", color="#e08020", lw=1.8,
        label=f"Gaussiana ajustada\nmu={mean:.1f}  sigma={std:.3f}",
    )
    ax10.axvline(black, color="#555", lw=0.9, ls=":", label=f"Black = {black}")
    ax10.axvline(mean,  color="#c04000", lw=1.1, ls="--", label=f"Media = {mean:.1f}")
    ax10.axvline(
        mean + 5 * std, color="#900", lw=0.8, ls=":", alpha=0.7,
        label=f"Hot thr = {mean + 5 * std:.0f}",
    )
    ax10.set_xlabel("ADU (valor raw del sensor)", fontsize=8)
    ax10.set_ylabel("Número de píxeles", fontsize=8)
    ax10.set_title("Histograma RAW ADU", fontsize=9, color="#1a1a2e", pad=4)
    ax10.legend(fontsize=6.5, framealpha=0.9)
    ax10.tick_params(labelsize=7)
    ax10.text(
        0.5, -0.13,
        f"Peak = {peak_adu:.0f} ADU    Dark signal = {dark_signal:.3f} ADU    Saturación = {sat_pct:.4f}%",
        transform=ax10.transAxes, ha="center", fontsize=7, color="#555",
    )

    # ── [1,1] Diagnóstico texto ───────────────────────────────────────────
    ax11 = fig.add_subplot(gs[1, 1])
    ax11.axis("off")
    ax11.set_facecolor("#f7f7f5")
    ax11.text(
        0.5, 0.98, "DARK FRAME DIAGNOSIS",
        transform=ax11.transAxes, ha="center", fontsize=9,
        fontweight="bold", color="#1a1a2e", va="top",
    )

    sep = 0.044
    y   = 0.91

    def row(ax, y, label, valor, ok=True):
        c = "#1a5a2a" if ok else "#9a2a2a"
        ax.text(
            0.04, y, label, transform=ax.transAxes,
            fontsize=6.5, color="#444", va="top", fontfamily="monospace",
        )
        ax.text(
            0.96, y, valor, transform=ax.transAxes,
            fontsize=6.5, color=c, va="top", ha="right",
            fontfamily="monospace", fontweight="bold",
        )

    row(ax11, y, "A/D depth",        "14-bit  (Max DN = 16383)")
    y -= sep
    row(ax11, y, "Black level",      f"{black} ADU")
    y -= sep
    row(ax11, y, "Media medida",     f"{mean:.3f} ADU")
    y -= sep
    row(ax11, y, "Sigma (ruido)",
        f"{std:.4f} ADU   (ref. {CAM['read_noise_ref']:.2f})",
        ok=std <= CAM["read_noise_ref"] * 1.5)
    y -= sep
    row(ax11, y, "Dark signal",
        f"{dark_signal:.3f} ADU en {CAM['exp']}s   (ref. {dark_signal_teo:.3f})",
        ok=abs(dark_signal) < max(dark_signal_teo * 5, 2.0))
    y -= sep
    row(ax11, y, "Ruido master",     f"{std_m:.5f} ADU  (÷√{n_frames})")
    y -= sep
    row(ax11, y, "Mejora SNR",       f"×{std / std_m:.2f}  (teórico ×{np.sqrt(n_frames):.2f})")
    y -= sep
    row(ax11, y, "Hot pixels",       f"{hot_n:,}  ({hot_pct:.3f}%)", ok=hot_pct < 0.5)
    y -= sep
    row(ax11, y, "Banding filas",    f"{cv_row:.4f}%", ok=cv_row < 0.2)
    y -= sep
    row(ax11, y, "Banding columnas", f"{cv_col:.4f}%", ok=cv_col < 0.2)
    y -= sep
    if n_frames > 1:
        row(ax11, y, "Sigma-clip",   f"{rejected_n:,} px rechazados ({rejected_pct:.3f}%)")
    else:
        row(ax11, y, "Frames",       "Frame único — sin sigma-clip")
    y -= sep
    row(ax11, y, "Light leak",
        "No detectado" if not leak else f"DETECTADO zona {zona_max}",
        ok=not leak)
    y -= sep
    row(ax11, y, "Diff RMS vs ideal",
        f"{rms_d * 100:.4f}% del rango dinámico", ok=rms_d * 100 < 0.1)
    y -= sep
    gh_ok  = grad["direction"] == "UNIFORME"
    gh_txt = (
        f"UNIFORME  (Δ={grad['diff']:+.3f} ADU)"
        if gh_ok
        else f"Mayor en {grad['direction']}  (Δ={grad['diff']:+.3f} ADU)"
    )
    row(ax11, y, "Gradiente H", gh_txt, ok=gh_ok)
    y -= sep
    gv_ok  = grad_v["direction"] == "UNIFORME"
    gv_txt = (
        f"UNIFORME  (Δ={grad_v['diff']:+.3f} ADU)"
        if gv_ok
        else f"Mayor en {grad_v['direction']}  (Δ={grad_v['diff']:+.3f} ADU)"
    )
    row(ax11, y, "Gradiente V", gv_txt, ok=gv_ok)
    y -= sep
    row(ax11, y, "Test KS vs Normal",
        f"D={ks_stat:.4f}  p={ks_pval:.2e}  "
        f"{'gaussiano' if ks_pval > 0.05 else 'NO gaussiano'}",
        ok=ks_pval > 0.05)
    y -= sep

    # Línea separadora + resumen interpretativo
    y -= sep * 0.3
    ax11.plot(
        [0.04, 0.96], [y + sep * 0.3, y + sep * 0.3],
        color="#ccc", lw=0.6, transform=ax11.transAxes,
    )
    y -= sep * 0.4

    interps = [
        ("Ruido",
         "ok" if std <= CAM["read_noise_ref"] * 1.5 else "ALTO",
         std <= CAM["read_noise_ref"] * 1.5),
        ("Banding",
         "sin banding" if cv_row < 0.2 and cv_col < 0.2 else "DETECTADO",
         cv_row < 0.2 and cv_col < 0.2),
        ("Hot pixels",
         f"{hot_pct:.3f}% — normal" if hot_pct < 0.5 else f"{hot_pct:.2f}% — ALTO",
         hot_pct < 0.5),
        ("Light leak",
         "sin light leak" if not leak else "TAPAR VISOR",
         not leak),
        ("Frames",
         f"{n_frames} apilados — SNR ×{np.sqrt(n_frames):.1f}" if n_frames > 1 else "frame único",
         n_frames > 1),
        ("Gradiente H",
         "uniforme" if gh_ok else f"asimétrico ({grad['direction']})",
         gh_ok),
        ("Gradiente V",
         "uniforme" if gv_ok else f"asimétrico ({grad_v['direction']})",
         gv_ok),
        ("Test KS",
         "gaussiano" if ks_pval > 0.05 else f"no gaussiano (p={ks_pval:.2e})",
         ks_pval > 0.05),
    ]
    for label, val, ok in interps:
        c = "#1a5a2a" if ok else "#9a2a2a"
        ax11.text(
            0.04, y, f"{label}:", transform=ax11.transAxes,
            fontsize=6, color="#444", va="top",
        )
        ax11.text(
            0.96, y, val, transform=ax11.transAxes,
            fontsize=6, color=c, va="top", ha="right", fontweight="bold",
        )
        y -= sep

    n_ok    = sum([
        std <= CAM["read_noise_ref"] * 1.5,
        cv_row < 0.2, cv_col < 0.2,
        hot_pct < 0.5, std_m < 1.0, not leak,
    ])
    quality = ["POOR", "POOR", "ACCEPTABLE", "GOOD", "GOOD", "EXCELLENT", "EXCELLENT"][n_ok]
    qcol    = ["#9a2a2a", "#9a2a2a", "#b87a10", "#2a7a4a", "#2a7a4a", "#1a5a2a", "#1a5a2a"][n_ok]
    ax11.text(
        0.5, 0.04, f"Dark frame quality: {quality}",
        transform=ax11.transAxes, ha="center", fontsize=9.5,
        fontweight="bold", color=qcol, va="bottom",
    )

    # ── [1,2] Ideal (arriba) + Diferencia espacial (abajo) ───────────────
    gs12 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2], hspace=0.55)

    ax_id = fig.add_subplot(gs12[0])
    ideal_s = ideal[::sc, ::sc]
    im_id   = ax_id.imshow(ideal_s, cmap="gray", vmin=vlo, vmax=vhi, aspect="auto")
    plt.colorbar(im_id, ax=ax_id, fraction=0.046, pad=0.04).ax.tick_params(labelsize=5)
    ax_id.axis("off")
    ax_id.set_title("Simulated Ideal Dark", fontsize=8, color="#1a1a2e", pad=3)
    ax_id.text(
        0.5, -0.10,
        f"Normal(μ={mean:.1f}, σ={std:.3f})  — parámetros del master",
        transform=ax_id.transAxes, ha="center", fontsize=6, color="#555", style="italic",
    )

    ax_df = fig.add_subplot(gs12[1])
    diff_s = diff_img[::sc, ::sc]
    vlim   = max(abs(np.percentile(diff_s, 0.5)), abs(np.percentile(diff_s, 99.5)), 0.0005)
    im_df  = ax_df.imshow(diff_s, cmap="gray", vmin=-vlim, vmax=vlim, aspect="auto")
    cbar_d = plt.colorbar(im_df, ax=ax_df, fraction=0.046, pad=0.04)
    cbar_d.ax.tick_params(labelsize=5)
    cbar_d.set_label("delta norm.", fontsize=5.5)
    ax_df.axis("off")
    ax_df.set_title("Difference: Tu Dark − Ideal", fontsize=8, color="#1a1a2e", pad=3)
    has_pattern = rms_d * 100 > 0.1
    ax_df.text(
        0.5, -0.10,
        f"RMS = {rms_d * 100:.4f}%  — "
        f"{'patrón espacial detectado' if has_pattern else 'sin estructura espacial'}",
        transform=ax_df.transAxes, ha="center", fontsize=6,
        color="#c04000" if has_pattern else "#2a7a4a", style="italic",
    )

    output_path = os.path.join(carpeta_salida, "dark_diagnostic.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


# -- Main ------------------------------------------------------------------


def main(entrada=None, show_plot=True, callback_imagen=None):
    if entrada is None:
        if len(sys.argv) < 2:
            entrada = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dark")
        else:
            entrada = sys.argv[1]

    if not os.path.exists(entrada):
        print(f"\n  Error: no se encuentra {entrada!r}")
        print("  Uso: python master_dark.py [archivo.NEF | archivo.FIT | carpeta/]\n")
        sys.exit(1)

    print("\n==========================================")
    print("  Dark Frame Diagnostic - Nikon D5600")
    print("==========================================")

    data, n_frames, paths, rejected_pct, rejected_n, resultados = cargar_frames(
        entrada, callback_imagen=callback_imagen
    )
    nombre = paths[0] if len(paths) == 1 else os.path.join(entrada, "master_dark")

    print(f"  Resolucion : {data.shape[1]}x{data.shape[0]} px")
    print(f"  Frames     : {n_frames}")
    print(f"  Media      : {np.mean(data):.2f} ADU")

    grad_h = analizar_gradiente_horizontal(data)
    grad_v = analizar_gradiente_vertical(data)
    print(
        f"  Gradiente H: {grad_h['direction']}  "
        f"(Izq={grad_h['left_mean']:.3f}  Der={grad_h['right_mean']:.3f}  "
        f"d={grad_h['diff']:+.3f} ADU)"
    )
    print(
        f"  Gradiente V: {grad_v['direction']}  "
        f"(Top={grad_v['top_mean']:.3f}  Bot={grad_v['bottom_mean']:.3f}  "
        f"d={grad_v['diff']:+.3f} ADU)"
    )

    generar(data, n_frames, nombre, entrada, rejected_pct, rejected_n, grad_h, grad_v, show_plot)
    return grad_h, grad_v, resultados


if __name__ == "__main__":
    main()
