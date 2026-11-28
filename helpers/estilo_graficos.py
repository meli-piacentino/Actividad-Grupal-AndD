"""Paleta y tipografía compartidas por las figuras del proyecto."""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap


TINTA = "#172C3B"
GRIS = "#52677B"
CUADRICULA = "#DBE5EB"
AZUL = "#245E83"
TURQUESA = "#147D82"
CORAL = "#B64B39"
VIOLETA = "#655197"
AZUL_CLARO = "#A7C8DB"
GRIS_CLARO = "#AAB7C4"
PALETA = (AZUL, TURQUESA, VIOLETA, CORAL, GRIS, "#A47426")
COLORES_READMISION = {"NO": GRIS, ">30": AZUL, "<30": CORAL, 0: GRIS, 1: CORAL}

MAPA_MAGNITUD = LinearSegmentedColormap.from_list(
    "magnitud", ("#F4F8FB", "#BDDDE2", "#72B1BC", "#267D8A", "#153E59")
)
MAPA_CORRELACION = LinearSegmentedColormap.from_list(
    "correlacion", ("#594580", "#B5A3CE", "#F7F9FC", "#82C4C5", "#166877")
)


def configurar_graficos():
    """Aplica el estilo a las figuras que se creen a partir de esta llamada."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": CUADRICULA,
        "axes.labelcolor": TINTA,
        "axes.titlecolor": TINTA,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.prop_cycle": mpl.cycler(color=PALETA),
        "grid.color": CUADRICULA,
        "text.color": TINTA,
        "xtick.color": GRIS,
        "ytick.color": GRIS,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })
