"""
Generador de dark simulado -- TIFF 16-bit totalmente oscuro.

Crea una imagen sintetica con las mismas dimensiones que el Nikon D5600
(4016 x 6016 px, area visible RAW) cuyas estadisticas reproducen un dark
"ideal teorico":

  - Mean  = 600 ADU  (black level del D5600 ISO 200)
  - Sigma = 2.74     (read noise de referencia)
  - Sin gradientes, sin light leak, sin hot pixels.

El archivo resultante se guarda como TIFF de 16-bit en la carpeta
`dark_simulado/` junto al proyecto, de modo que app_gui.py pueda
seleccionar esa carpeta y procesarla como si fueran NEFs reales.

Uso:
    python crear_dark_simulado.py            # 1 frame
    python crear_dark_simulado.py 5          # 5 frames (para probar apilado)
"""

import os
import sys
import numpy as np
from PIL import Image

# Parametros del sensor (identicos a master_dark.CAM)
BLACK_LEVEL    = 600       # ADU -- punto cero del sensor D5600 ISO 200
READ_NOISE_REF = 2.74      # ADU -- sigma de referencia
H, W           = 4016, 6016  # alto x ancho del area visible (D5600)

# Carpeta destino
OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "dark_simulado",
)


def generar_frame(seed=0):
    """
    Genera un frame totalmente oscuro de shape (H, W) en uint16.

    Distribucion Normal(mean=BLACK_LEVEL, sigma=READ_NOISE_REF) clipeada
    al rango [0, 65535] y redondeada al entero mas cercano con np.rint()
    para evitar el sesgo de -0.5 ADU que produce astype() (truncamiento
    hacia 0). Asi el mean medido del TIFF es exactamente 600.000 y los
    paneles del diagnostico (Perfil Radial, Histograma vs Gaussiana, KS
    test) funcionan con datos estadisticamente bien definidos.
    """
    rng   = np.random.default_rng(seed=42 + seed)
    frame = rng.normal(loc=BLACK_LEVEL, scale=READ_NOISE_REF, size=(H, W))
    np.clip(frame, 0, 65535, out=frame)
    # np.rint redondea al entero mas cercano (banker's rounding) en lugar
    # de truncar hacia 0 -> sin sesgo sistematico en la media.
    return np.rint(frame).astype(np.uint16)


def guardar_tiff(arr, ruta):
    """Guarda un array uint16 (H, W) como TIFF 16-bit (sin compresion)."""
    # frombuffer evita el DeprecationWarning de Pillow 12 sobre el parametro 'mode'
    h, w = arr.shape
    img  = Image.frombuffer("I;16", (w, h), arr.tobytes(), "raw", "I;16", 0, 1)
    img.save(ruta, format="TIFF", compression=None)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if n < 1:
        print("  [ERROR] El numero de frames debe ser >= 1.")
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    print("")
    print("==========================================")
    print("  Generador de Dark Simulado")
    print("==========================================")
    print(f"  Dimensiones : {W} x {H} px")
    print(f"  Black level : {BLACK_LEVEL} ADU")
    print(f"  Sigma       : {READ_NOISE_REF:.2f} ADU")
    print(f"  Frames      : {n}")
    print(f"  Carpeta     : {OUT_DIR}")
    print("")

    for i in range(n):
        frame  = generar_frame(seed=i)
        nombre = f"dark_sim_{i + 1:03d}.tif"
        ruta   = os.path.join(OUT_DIR, nombre)
        guardar_tiff(frame, ruta)

        m  = float(np.mean(frame))
        s  = float(np.std(frame))
        mn = int(np.min(frame))
        mx = int(np.max(frame))
        print(f"  [{i + 1}/{n}] {nombre}  "
              f"mean={m:.3f}  sigma={s:.3f}  min={mn}  max={mx}")

    print("")
    print(f"  [OK] {n} archivo(s) TIFF creado(s) en:")
    print(f"       {OUT_DIR}")
    print("  Abre app_gui.py y selecciona esa carpeta para probarlo.")
    print("")


if __name__ == "__main__":
    main()
