import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from tkinter import ttk
import os
import glob
import threading
import time
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import master_dark

# ═══════════════════════════════════════════════════════════════════════════
#  TOKENS DE DISEÑO
# ═══════════════════════════════════════════════════════════════════════════

BG_BASE      = "#0f172a"
BG_SURFACE   = "#1e293b"
BG_ELEVATED  = "#2d3f55"
ACCENT_BLUE  = "#3b82f6"
ACCENT_GREEN = "#22c55e"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED   = "#ef4444"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED   = "#94a3b8"
TEXT_DIM     = "#475569"
BORDER       = "#334155"

FONT_TITLE    = ("Segoe UI", 17, "bold")
FONT_SUBTITLE = ("Segoe UI", 9)
FONT_LABEL    = ("Segoe UI", 9)
FONT_LABEL_B  = ("Segoe UI", 9, "bold")
FONT_STATUS   = ("Segoe UI", 10, "bold")
FONT_MONO     = ("Consolas", 8)
FONT_MONO_B   = ("Consolas", 8, "bold")
FONT_CARD     = ("Segoe UI", 8)

PAD = 8


# ═══════════════════════════════════════════════════════════════════════════
#  ESTADO GLOBAL
# ═══════════════════════════════════════════════════════════════════════════
ruta_seleccionada = ""
_tiempo_inicio    = 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS DE BOTONES — efectos hover
# ═══════════════════════════════════════════════════════════════════════════
def _btn_hover(btn, color_hover, color_base):
    btn.bind("<Enter>", lambda _: btn.config(bg=color_hover))
    btn.bind("<Leave>", lambda _: btn.config(bg=color_base))


def _hacer_boton(parent, texto, comando, color, color_hover, ancho=22):
    btn = tk.Button(
        parent, text=texto, command=comando,
        bg=color, fg=TEXT_PRIMARY,
        font=FONT_LABEL_B,
        relief="flat", bd=0,
        padx=PAD * 2, pady=PAD,
        width=ancho,
        cursor="hand2",
        activebackground=color_hover,
        activeforeground=TEXT_PRIMARY,
    )
    _btn_hover(btn, color_hover, color)
    return btn


def _separador(parent, color=BORDER, pady=(0, 0)):
    tk.Frame(parent, bg=color, height=1).pack(fill="x", pady=pady)


def _tarjeta(parent, **kwargs):
    f = tk.Frame(parent, bg=BG_SURFACE, **kwargs)
    f.pack(fill="x", padx=PAD * 2, pady=(0, PAD))
    return f


# ═══════════════════════════════════════════════════════════════════════════
#  LÓGICA DE NEGOCIO
# ═══════════════════════════════════════════════════════════════════════════
def _contar_nef(ruta):
    """Cuenta darks soportados (NEF reales + TIFFs de prueba + FITS)."""
    return len(set(
        glob.glob(os.path.join(ruta, "*.NEF")) +
        glob.glob(os.path.join(ruta, "*.nef")) +
        glob.glob(os.path.join(ruta, "*.TIF")) +
        glob.glob(os.path.join(ruta, "*.tif")) +
        glob.glob(os.path.join(ruta, "*.TIFF")) +
        glob.glob(os.path.join(ruta, "*.tiff")) +
        glob.glob(os.path.join(ruta, "*.FIT")) +
        glob.glob(os.path.join(ruta, "*.fit")) +
        glob.glob(os.path.join(ruta, "*.FITS")) +
        glob.glob(os.path.join(ruta, "*.fits"))
    ))


def seleccionar_carpeta():
    global ruta_seleccionada
    ruta = filedialog.askdirectory(title="Seleccionar carpeta con dark frames")
    if not ruta:
        return
    ruta_seleccionada = os.path.normpath(ruta.strip())
    n = _contar_nef(ruta_seleccionada)

    lbl_path_val.config(text=f"{ruta_seleccionada}", fg=TEXT_PRIMARY)
    lbl_path_count.config(
        text=f"{n} imagen{'es' if n != 1 else ''} detectada{'s' if n != 1 else ''} (.NEF / .TIF / .FIT)",
        fg=ACCENT_GREEN if n > 0 else ACCENT_RED,
    )
    btn_run.config(state="normal" if n > 0 else "disabled")
    _limpiar_resultados()


def obtener_ultima_imagen():
    if not ruta_seleccionada:
        return None
    imgs = sorted(
        glob.glob(os.path.join(ruta_seleccionada, "dark_*.png")),
        key=os.path.getmtime,
    )
    return imgs[-1] if imgs else None


def _limpiar_resultados():
    texto_resultados.config(state="normal")
    texto_resultados.delete("1.0", "end")
    texto_resultados.config(state="disabled")
    _set_status("", "")
    lbl_grad_h_direction.config(text="—", fg=TEXT_MUTED)
    lbl_grad_h_values.config(text="—", fg=TEXT_MUTED)
    lbl_grad_v_direction.config(text="—", fg=TEXT_MUTED)
    lbl_grad_v_values.config(text="—", fg=TEXT_MUTED)
    progress_bar["value"] = 0
    lbl_elapsed.config(text="")


# ═══════════════════════════════════════════════════════════════════════════
#  ESTADO / PROGRESO
# ═══════════════════════════════════════════════════════════════════════════
def _set_status(texto, color):
    status_label.config(text=texto, fg=color or TEXT_MUTED)


def _set_progreso(index, total):
    progress_bar["maximum"] = total
    progress_bar["value"]   = index
    pct = int(index / total * 100) if total else 0
    lbl_pct.config(text=f"{pct}%")
    lbl_elapsed.config(text=f"{time.time() - _tiempo_inicio:.1f}s")


# ═══════════════════════════════════════════════════════════════════════════
#  CALLBACK POR IMAGEN (llamado desde hilo worker → agenda en hilo principal)
# ═══════════════════════════════════════════════════════════════════════════
def _callback_imagen(index, total, filename, grad_h, grad_v=None):
    ventana.after(0, _mostrar_resultado_imagen, index, total, filename, grad_h, grad_v)


def _mostrar_resultado_imagen(index, total, filename, grad_h, grad_v=None):
    dh  = grad_h["direction"]
    izq = grad_h["left_mean"]
    der = grad_h["right_mean"]
    dh_delta = grad_h["diff"]
    dh_r2    = grad_h["r_squared"]

    flecha_h = "←" if dh == "IZQUIERDA" else ("→" if dh == "DERECHA" else "↔")
    tag      = "uniforme" if dh == "UNIFORME" else "asimetrico"

    linea = (
        f"[{index:02d}/{total:02d}]  {filename}\n"
        f"         H {flecha_h} {dh:<10}  "
        f"Izq: {izq:+.3f} ADU   Der: {der:+.3f} ADU   "
        f"ΔH: {dh_delta:+.3f} ADU   R²: {dh_r2:.4f}\n"
    )

    if grad_v is not None:
        dv = grad_v["direction"]
        top = grad_v["top_mean"]
        bot = grad_v["bottom_mean"]
        dv_delta = grad_v["diff"]
        dv_r2    = grad_v["r_squared"]
        flecha_v = "↑" if dv == "ARRIBA" else ("↓" if dv == "ABAJO" else "↕")
        tag = "uniforme" if (dh == "UNIFORME" and dv == "UNIFORME") else "asimetrico"
        linea += (
            f"         V {flecha_v} {dv:<10}  "
            f"Top: {top:+.3f} ADU   Bot: {bot:+.3f} ADU   "
            f"ΔV: {dv_delta:+.3f} ADU   R²: {dv_r2:.4f}\n"
        )

    texto_resultados.config(state="normal")
    texto_resultados.insert("end", linea, tag)
    texto_resultados.see("end")
    texto_resultados.config(state="disabled")

    _set_status(f"Procesando imagen {index} de {total}…", ACCENT_BLUE)
    _set_progreso(index, total)


# ═══════════════════════════════════════════════════════════════════════════
#  WORKER (hilo secundario)
# ═══════════════════════════════════════════════════════════════════════════
def _worker(carpeta_path, contenedor):
    try:
        grad_h, grad_v, resultados = master_dark.main(
            carpeta_path,
            show_plot=False,
            callback_imagen=_callback_imagen,
        )
        contenedor["grad_h_master"] = grad_h
        contenedor["grad_v_master"] = grad_v
        contenedor["resultados"]    = resultados
        contenedor["error"]         = None
    except Exception as e:
        contenedor["grad_h_master"] = None
        contenedor["grad_v_master"] = None
        contenedor["resultados"]    = []
        contenedor["error"]         = str(e)


# ═══════════════════════════════════════════════════════════════════════════
#  POLLING — verifica el hilo cada 200 ms desde el hilo principal
# ═══════════════════════════════════════════════════════════════════════════
def _verificar_hilo(hilo, contenedor):
    if hilo.is_alive():
        ventana.after(200, _verificar_hilo, hilo, contenedor)
        return

    btn_select.config(state="normal")
    btn_run.config(state="normal")
    elapsed = time.time() - _tiempo_inicio

    if contenedor["error"]:
        _set_status("Error en el procesamiento", ACCENT_RED)
        progress_bar["value"] = 0
        lbl_pct.config(text="")
        messagebox.showerror("Error", contenedor["error"])
        return

    grad_h     = contenedor["grad_h_master"]
    grad_v     = contenedor["grad_v_master"]
    resultados = contenedor["resultados"]
    n          = len(resultados)

    _set_progreso(n, n)
    _set_status(
        f"Proceso culminado — {n} imagen{'es' if n != 1 else ''} · {elapsed:.1f}s",
        ACCENT_GREEN,
    )

    texto_resultados.config(state="normal")
    texto_resultados.insert("end", "─" * 80 + "\n", "separador")
    texto_resultados.insert("end", f"  MASTER apilado de {n} frame(s)\n", "titulo_master")
    texto_resultados.config(state="disabled")

    # Tarjeta gradiente H
    if grad_h:
        dh  = grad_h["direction"]
        col = ACCENT_GREEN if dh == "UNIFORME" else ACCENT_AMBER
        lbl_grad_h_direction.config(text=f"H — Mayor en: {dh}", fg=col)
        lbl_grad_h_values.config(
            text=(
                f"Izquierda: {grad_h['left_mean']:.3f} ADU   |   "
                f"Derecha: {grad_h['right_mean']:.3f} ADU   |   "
                f"Δ = {grad_h['diff']:+.3f} ADU   |   "
                f"R² = {grad_h['r_squared']:.4f}"
            ),
            fg=TEXT_MUTED,
        )

    # Tarjeta gradiente V
    if grad_v:
        dv  = grad_v["direction"]
        col = ACCENT_GREEN if dv == "UNIFORME" else ACCENT_AMBER
        lbl_grad_v_direction.config(text=f"V — Mayor en: {dv}", fg=col)
        lbl_grad_v_values.config(
            text=(
                f"Superior: {grad_v['top_mean']:.3f} ADU   |   "
                f"Inferior: {grad_v['bottom_mean']:.3f} ADU   |   "
                f"Δ = {grad_v['diff']:+.3f} ADU   |   "
                f"R² = {grad_v['r_squared']:.4f}"
            ),
            fg=TEXT_MUTED,
        )

    resultado = obtener_ultima_imagen()
    if resultado:
        _mostrar_en_matplotlib(resultado)
    else:
        messagebox.showwarning("Aviso", "No se encontró la imagen diagnóstico generada.")


# ═══════════════════════════════════════════════════════════════════════════
#  MOSTRAR PNG EN MATPLOTLIB
# ═══════════════════════════════════════════════════════════════════════════
def _mostrar_en_matplotlib(ruta_img):
    img = mpimg.imread(ruta_img)
    fig, ax = plt.subplots(figsize=(18, 11))
    fig.canvas.manager.set_window_title("Dark Frame Diagnostic")
    ax.imshow(img)
    ax.axis("off")
    plt.tight_layout(pad=0)
    plt.show(block=False)


# ═══════════════════════════════════════════════════════════════════════════
#  EJECUTAR PROCESO
# ═══════════════════════════════════════════════════════════════════════════
def ejecutar_proceso():
    global _tiempo_inicio
    if not ruta_seleccionada:
        messagebox.showwarning("Aviso", "Selecciona una carpeta con archivos NEF, TIFF o FITS primero.")
        return

    _limpiar_resultados()
    btn_select.config(state="disabled")
    btn_run.config(state="disabled")

    n_total = _contar_nef(ruta_seleccionada)
    progress_bar["maximum"] = n_total
    progress_bar["value"]   = 0
    lbl_pct.config(text="0%")
    _set_status("Cargando imágenes…", ACCENT_BLUE)

    texto_resultados.config(state="normal")
    texto_resultados.insert(
        "end",
        f"  Carpeta: {ruta_seleccionada}\n"
        f"{'─' * 80}\n"
        f"  Leyenda:\n"
        f"    H ← / →  = gradiente horizontal  (izquierda / derecha domina)\n"
        f"    V ↑ / ↓  = gradiente vertical     (arriba / abajo domina)\n"
        f"    ↔ / ↕    = uniforme (sin gradiente significativo)\n"
        f"    Δ        = diferencia entre mitades (negativo → primera mitad domina)\n"
        f"    R²       = ajuste lineal (0 = sin tendencia · 1 = gradiente perfecto)\n"
        f"{'─' * 80}\n",
        "cabecera",
    )
    texto_resultados.config(state="disabled")

    _tiempo_inicio = time.time()
    carpeta_path   = os.path.abspath(ruta_seleccionada)
    contenedor     = {
        "grad_h_master": None,
        "grad_v_master": None,
        "resultados":    [],
        "error":         None,
    }

    hilo = threading.Thread(
        target=_worker,
        args=(carpeta_path, contenedor),
        daemon=True,
    )
    hilo.start()
    ventana.after(200, _verificar_hilo, hilo, contenedor)


# ═══════════════════════════════════════════════════════════════════════════
#  CONSTRUCCIÓN DE LA VENTANA
# ═══════════════════════════════════════════════════════════════════════════
ventana = tk.Tk()
ventana.title("Dark Frame Analyzer")
ventana.geometry("820x700")
ventana.minsize(700, 560)
ventana.configure(bg=BG_BASE)
ventana.resizable(True, True)

# Estilo global ttk
style = ttk.Style(ventana)
style.theme_use("clam")
style.configure(
    "Dark.Horizontal.TProgressbar",
    troughcolor=BG_ELEVATED, background=ACCENT_BLUE,
    bordercolor=BG_SURFACE,  lightcolor=ACCENT_BLUE,
    darkcolor=ACCENT_BLUE,   thickness=8,
)

# Franja de acento superior
tk.Frame(ventana, bg=ACCENT_BLUE, height=3).pack(fill="x")

# ═══════════════════════ CABECERA ═════════════════════════════════════════
frame_header = tk.Frame(ventana, bg=BG_BASE)
frame_header.pack(fill="x", padx=PAD * 3, pady=(PAD * 2, PAD))

tk.Label(
    frame_header, text="Dark Frame Analyzer",
    font=FONT_TITLE, fg=TEXT_PRIMARY, bg=BG_BASE,
).pack(side="left")

tk.Label(
    frame_header, text="Nikon D5600  ·  ISO 200  ·  14-bit RAW",
    font=FONT_SUBTITLE, fg=TEXT_DIM, bg=BG_BASE,
).pack(side="left", padx=(PAD * 2, 0), pady=(6, 0))

_separador(ventana, pady=(0, PAD))

# ═══════════════════════ BARRA DE ACCIONES ════════════════════════════════
frame_toolbar = tk.Frame(ventana, bg=BG_BASE)
frame_toolbar.pack(fill="x", padx=PAD * 3, pady=(0, PAD))

btn_select = _hacer_boton(
    frame_toolbar, texto="📂  Seleccionar carpeta",
    comando=seleccionar_carpeta, color=ACCENT_BLUE, color_hover="#2563eb", ancho=22,
)
btn_select.pack(side="left", padx=(0, PAD))

btn_run = _hacer_boton(
    frame_toolbar, texto="▶  Procesar imágenes",
    comando=ejecutar_proceso, color="#16a34a", color_hover="#15803d", ancho=22,
)
btn_run.pack(side="left")
btn_run.config(state="disabled")

ventana.bind("<Return>",    lambda _: ejecutar_proceso())
ventana.bind("<Control-o>", lambda _: seleccionar_carpeta())

# ═══════════════════════ TARJETA DE RUTA ══════════════════════════════════
card_path = tk.Frame(ventana, bg=BG_SURFACE, padx=PAD * 2, pady=PAD + 2)
card_path.pack(fill="x", padx=PAD * 3, pady=(0, PAD))

tk.Label(card_path, text="📂", font=("Segoe UI", 12), fg=TEXT_MUTED, bg=BG_SURFACE
         ).grid(row=0, column=0, rowspan=2, padx=(0, PAD))

lbl_path_val = tk.Label(
    card_path, text="Ninguna carpeta seleccionada",
    font=FONT_LABEL, fg=TEXT_MUTED, bg=BG_SURFACE, anchor="w",
)
lbl_path_val.grid(row=0, column=1, sticky="w")

lbl_path_count = tk.Label(
    card_path, text="Selecciona una carpeta con archivos .NEF, .TIF o .FIT  ·  Ctrl+O",
    font=FONT_CARD, fg=TEXT_DIM, bg=BG_SURFACE, anchor="w",
)
lbl_path_count.grid(row=1, column=1, sticky="w")
card_path.columnconfigure(1, weight=1)

# ═══════════════════════ PROGRESO ═════════════════════════════════════════
frame_progress = tk.Frame(ventana, bg=BG_BASE)
frame_progress.pack(fill="x", padx=PAD * 3, pady=(0, PAD // 2))

frame_status_row = tk.Frame(frame_progress, bg=BG_BASE)
frame_status_row.pack(fill="x")

status_label = tk.Label(
    frame_status_row, text="", font=FONT_STATUS, fg=TEXT_MUTED, bg=BG_BASE, anchor="w",
)
status_label.pack(side="left")

lbl_elapsed = tk.Label(
    frame_status_row, text="", font=FONT_CARD, fg=TEXT_DIM, bg=BG_BASE, anchor="e",
)
lbl_elapsed.pack(side="right")

lbl_pct = tk.Label(
    frame_status_row, text="", font=FONT_CARD, fg=TEXT_DIM, bg=BG_BASE, anchor="e",
)
lbl_pct.pack(side="right", padx=(0, PAD))

progress_bar = ttk.Progressbar(
    frame_progress, style="Dark.Horizontal.TProgressbar",
    orient="horizontal", mode="determinate",
)
progress_bar.pack(fill="x", pady=(4, 0))

# ═══════════════════════ PANEL DE RESULTADOS ══════════════════════════════
frame_results = tk.Frame(ventana, bg=BG_BASE)
frame_results.pack(fill="both", expand=True, padx=PAD * 3, pady=(PAD, 0))

frame_res_header = tk.Frame(frame_results, bg=BG_BASE)
frame_res_header.pack(fill="x", pady=(0, 4))

tk.Label(
    frame_res_header, text="RESULTADOS POR IMAGEN",
    font=("Segoe UI", 8, "bold"), fg=TEXT_DIM, bg=BG_BASE,
).pack(side="left")

tk.Label(
    frame_res_header, text="H: ← IZQUIERDA  ↔ UNIFORME  → DERECHA   |   V: ↑ ARRIBA  ↕ UNIFORME  ↓ ABAJO",
    font=FONT_CARD, fg=TEXT_DIM, bg=BG_BASE,
).pack(side="right")

texto_resultados = scrolledtext.ScrolledText(
    frame_results, font=FONT_MONO,
    bg=BG_SURFACE, fg=TEXT_PRIMARY,
    insertbackground=TEXT_PRIMARY, selectbackground=ACCENT_BLUE,
    relief="flat", bd=0, state="disabled", wrap="none", height=9,
)
texto_resultados.pack(fill="both", expand=True)

texto_resultados.tag_configure("cabecera",      foreground=TEXT_DIM)
texto_resultados.tag_configure("separador",     foreground=TEXT_DIM)
texto_resultados.tag_configure("titulo_master", foreground=ACCENT_BLUE, font=FONT_MONO_B)
texto_resultados.tag_configure("uniforme",      foreground=ACCENT_GREEN)
texto_resultados.tag_configure("asimetrico",    foreground=ACCENT_AMBER)

# ═══════════════════════ TARJETA GRADIENTES MASTER ════════════════════════
card_grad = tk.Frame(ventana, bg=BG_SURFACE, padx=PAD * 2, pady=PAD + 2)
card_grad.pack(fill="x", padx=PAD * 3, pady=(PAD, PAD * 2))

# Encabezado
frame_grad_header = tk.Frame(card_grad, bg=BG_SURFACE)
frame_grad_header.pack(fill="x")

tk.Label(
    frame_grad_header, text="GRADIENTES DEL MASTER",
    font=("Segoe UI", 8, "bold"), fg=TEXT_DIM, bg=BG_SURFACE,
).pack(side="left")

tk.Label(
    frame_grad_header, text="Resultado sobre el dark apilado",
    font=FONT_CARD, fg=TEXT_DIM, bg=BG_SURFACE,
).pack(side="right")

tk.Frame(card_grad, bg=BORDER, height=1).pack(fill="x", pady=(4, 6))

# Gradiente H
lbl_grad_h_direction = tk.Label(
    card_grad, text="—", font=FONT_STATUS, fg=TEXT_MUTED, bg=BG_SURFACE, anchor="w",
)
lbl_grad_h_direction.pack(fill="x")

lbl_grad_h_values = tk.Label(
    card_grad, text="—", font=FONT_CARD, fg=TEXT_MUTED, bg=BG_SURFACE,
    anchor="w", wraplength=760, justify="left",
)
lbl_grad_h_values.pack(fill="x", pady=(1, 4))

# Separador interno
tk.Frame(card_grad, bg=BORDER, height=1).pack(fill="x", pady=(0, 4))

# Gradiente V
lbl_grad_v_direction = tk.Label(
    card_grad, text="—", font=FONT_STATUS, fg=TEXT_MUTED, bg=BG_SURFACE, anchor="w",
)
lbl_grad_v_direction.pack(fill="x")

lbl_grad_v_values = tk.Label(
    card_grad, text="—", font=FONT_CARD, fg=TEXT_MUTED, bg=BG_SURFACE,
    anchor="w", wraplength=760, justify="left",
)
lbl_grad_v_values.pack(fill="x", pady=(1, 0))

# ─────────────────────────────────────────────────────────────────────────
ventana.mainloop()
