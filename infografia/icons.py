from pathlib import Path
from io import BytesIO
from functools import lru_cache

import pymupdf
import matplotlib.pyplot as plt

from matplotlib.offsetbox import OffsetImage, AnnotationBbox


@lru_cache(maxsize=128)
def cargar_icono(ruta, color, grosor):

    # Leer el SVG original
    svg = Path(ruta).read_text(encoding="utf-8")

    # Personalizar color y grosor
    svg = svg.replace(
        'stroke="currentColor"',
        f'stroke="{color}"'
    )

    svg = svg.replace(
        'stroke-width="2"',
        f'stroke-width="{grosor}"'
    )

    # Abrir el SVG
    with pymupdf.open(
        stream=svg.encode("utf-8"),
        filetype="svg"
    ) as documento:

        # Convertir a PNG de alta resolución
        pagina = documento[0]

        pixmap = pagina.get_pixmap(
            dpi=600,
            alpha=True
        )

        imagen_png = pixmap.tobytes("png")

    # Convertir a una imagen compatible con Matplotlib
    imagen = plt.imread(
        BytesIO(imagen_png),
        format="png"
    )

    return imagen


def agregar_icono(
    ax,
    nombre,
    x,
    y,
    color="#157D80",
    zoom=0.25,
    grosor=2,
    carpeta="iconos",
    coordenadas="axes fraction"
):

    ruta = Path(carpeta) / f"{nombre}.svg"

    # Verificar que exista el archivo
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontró el ícono: {ruta}"
        )

    # Cargar el ícono
    imagen = cargar_icono(
        str(ruta.resolve()),
        color,
        grosor
    )

    # Incorporar el ícono al gráfico
    icono = AnnotationBbox(
        OffsetImage(imagen, zoom=zoom),
        (x, y),
        xycoords=coordenadas,
        frameon=False,
        pad=0
    )

    ax.add_artist(icono)

    return icono