"""Funciones de visualización para la infografía de diabetes.
Las funciones devuelven figuras; la notebook decide cuándo mostrarlas y exportarlas.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.lines import Line2D
from textwrap import fill
import plotly.graph_objects as go
import squarify
from icons import agregar_icono as _agregar_icono

CARPETA = Path(__file__).resolve().parent

def agregar_icono(*args, **kwargs):
    kwargs.setdefault("carpeta", CARPETA / "iconos")
    return _agregar_icono(*args, **kwargs)


def exportar_grafico(fig, nombre, carpeta=None):
    """Exporta una figura Matplotlib o Plotly en SVG y PNG."""
    carpeta = Path(carpeta) if carpeta is not None else CARPETA / "graficos"
    carpeta.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, go.Figure):
        fig.write_image(str(carpeta / f"{nombre}.svg"))
        fig.write_image(str(carpeta / f"{nombre}.png"), scale=3)
    else:
        fig.savefig(carpeta / f"{nombre}.svg", bbox_inches="tight", transparent=True)
        fig.savefig(carpeta / f"{nombre}.png", dpi=300, bbox_inches="tight", transparent=True)


def graficar_clasificacion_variables():
    """Genera la figura de clasificacion variables."""

    # Paleta de colores
    azul = "#609CF2"
    verde = "#48A69A"
    verde_claro = "#9BD3CA"
    gris = "#B8BEC6"
    texto = "#263238"

    fig, ax = plt.subplots(figsize=(14, 8))

    # Función para dibujar los nodos
    def dibujar_nodo(x, y, ancho, alto, cantidad, etiqueta, color):
        rect = FancyBboxPatch(
            (x - ancho / 2, y - alto / 2),
            ancho,
            alto,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor=color,
            edgecolor="none",
            alpha=0.25,
            zorder=2
        )

        ax.add_patch(rect)

        ax.text(
            x, y + 0.18, str(cantidad),
            ha="center", va="center",
            fontsize=24, fontweight="bold",
            color=texto
        )

        ax.text(
            x, y - 0.23, etiqueta,
            ha="center", va="center",
            fontsize=13, fontweight="bold",
            color=texto
        )


    # Función para conectar los nodos
    def conectar(x1, y1, x2, y2):
        punto_medio = (y1 + y2) / 2

        ax.plot(
            [x1, x1, x2, x2],
            [y1, punto_medio, punto_medio, y2],
            color="#9CA3AF",
            linewidth=1.5,
            zorder=1
        )


    # Nivel 1: Dataset original
    dibujar_nodo(7, 7, 3.5, 1.1, 50, "Variables", azul)

    # Nivel 2: Clasificación general
    dibujar_nodo(2, 5, 3.2, 1.1, 2, "Identificadores", gris)
    dibujar_nodo(6, 5, 3.2, 1.1, 8, "Numéricas", azul)
    dibujar_nodo(11, 5, 4, 1.1, 40, "Categóricas", verde)

    # Nivel 3: Clasificación específica
    dibujar_nodo(6, 3, 3.2, 1.1, 8, "Discretas", azul)
    dibujar_nodo(9.5, 3, 2.7, 1.1, 36, "Nominales", verde)
    dibujar_nodo(12.5, 3, 2.7, 1.1, 4, "Ordinales*", verde_claro)

    # Conexiones
    conectar(7, 6.45, 2, 5.55)
    conectar(7, 6.45, 6, 5.55)
    conectar(7, 6.45, 11, 5.55)

    conectar(6, 4.45, 6, 3.55)
    conectar(11, 4.45, 9.5, 3.55)
    conectar(11, 4.45, 12.5, 3.55)

    # Detalle de los identificadores
    ax.text(
        2, 4.15,
        "encounter_id\npatient_nbr",
        ha="center", va="top",
        fontsize=11, color=texto,
        linespacing=1.5
    )

    # Detalle de las variables discretas
    ax.text(
        6, 2.2,
        "Conteos y duración",
        ha="center", va="top",
        fontsize=11, color=texto
    )

    # Detalle de las variables ordinales
    ax.text(
        12.5, 2.2,
        "age\nweight\nmax_glu_serum*\nA1Cresult*",
        ha="center", va="top",
        fontsize=11, color=texto,
        linespacing=1.5
    )

    # Aclaración metodológica
    ax.text(
        7, 0.25,
        "* Los resultados de laboratorio presentan un orden clínico.\n"
        "Debido a la categoría None, se trataron originalmente como "
        "nominales durante el EDA del conjunto de entrenamiento.",
        ha="center", va="center",
        fontsize=11,
        color=texto,
        linespacing=1.5,
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor=verde,
            edgecolor="none",
            alpha=0.08
        )
    )

    ax.set_title(
        "Clasificación de las variables del dataset",
        fontsize=20,
        fontweight="bold",
        pad=20
    )

    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 8)
    ax.axis("off")

    plt.tight_layout()

    # Exportación
    return fig


def graficar_composicion_dataset():
    """Genera la figura de composicion dataset."""
    grupos_variables = pd.DataFrame({
        "grupo": [
            "Tratamiento farmacológico",
            "Información administrativa y hospitalaria",
            "Demografía y antropometría",
            "Diagnósticos",
            "Procedimientos y atención médica",
            "Utilización previa de servicios de salud",
            "Resultados de laboratorio",
            "Identificadores",
            "Variable objetivo"
        ],
        "cantidad": [25, 6, 4, 4, 3, 3, 2, 2, 1],
        "color": [
            "#488F88",
            "#5488BD",
            "#8BAFCF",
            "#6C9BB7",
            "#609CF2",
            "#79A9D9",
            "#7F9DAD",
            "#B8BEC6",
            "#E28C48"
        ]
    })

    # Verificar la cantidad total de variables
    assert grupos_variables["cantidad"].sum() == 50

    fig, ax = plt.subplots(figsize=(14, 8))

    # Etiquetas adaptadas al espacio disponible
    etiquetas = [
        "Tratamiento\nfarmacológico",
        "Información administrativa\ny hospitalaria",
        "Demografía y\nantropometría",
        "Diagnósticos",
        "Procedimientos\ny atención",
        "Utilización previa\nde servicios",
        "Resultados de\nlaboratorio",
        "Identificadores",
        "Variable\nobjetivo"
    ]

    # Calcular las dimensiones de los rectángulos
    dimensiones = squarify.normalize_sizes(
        grupos_variables["cantidad"],
        100, 100
    )

    rectangulos = squarify.squarify(
        dimensiones, 0, 0, 100, 100
    )

    # Dibujar cada rectángulo
    for i, rect in enumerate(rectangulos):

        x = rect["x"]
        y = rect["y"]
        ancho = rect["dx"]
        alto = rect["dy"]

        cantidad = grupos_variables.iloc[i]["cantidad"]
        color = grupos_variables.iloc[i]["color"]

        ax.add_patch(plt.Rectangle(
            (x, y),
            ancho,
            alto,
            facecolor=color,
            edgecolor="white",
            linewidth=3
        ))

        # Tamaño del texto según el espacio disponible
        if cantidad >= 10:
            fontsize_cantidad = 42
            fontsize_etiqueta = 20
        elif cantidad >= 4:
            fontsize_cantidad = 26
            fontsize_etiqueta = 13
        elif cantidad >= 2:
            fontsize_cantidad = 20
            fontsize_etiqueta = 11
        else:
            fontsize_cantidad = 16
            fontsize_etiqueta = 9

        color_texto = (
            "#263238" if i in [2, 5, 7]
            else "white"
        )

        # Cantidad de variables
        ax.text(
            x + ancho / 2,
            y + alto * 0.62,
            str(cantidad),
            ha="center",
            va="center",
            fontsize=fontsize_cantidad,
            fontweight="bold",
            color=color_texto
        )

        # Nombre del grupo
        ax.text(
            x + ancho / 2,
            y + alto * 0.35,
            etiquetas[i],
            ha="center",
            va="center",
            fontsize=fontsize_etiqueta,
            fontweight="medium",
            color=color_texto
        )

    ax.set_title(
        "Composición del dataset según el tipo de información",
        fontsize=20,
        fontweight="bold",
        pad=20
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    plt.tight_layout()

    # Exportación
    return fig


def graficar_distribucion_hospitalizaciones(df):
    """Genera la figura de distribucion hospitalizaciones."""
    # Cantidad de hospitalizaciones por paciente
    hospitalizaciones_por_paciente = df["patient_nbr"].value_counts()

    # Agrupar pacientes con seis o más hospitalizaciones
    distribucion = (
        hospitalizaciones_por_paciente
        .clip(upper=6)
        .value_counts()
        .reindex(range(1, 7), fill_value=0)
    )

    # Calcular porcentajes respecto del total de pacientes
    porcentajes = distribucion / distribucion.sum() * 100

    # Etiquetas del eje X
    etiquetas = ["1", "2", "3", "4", "5", "6 o más"]

    fig, ax = plt.subplots(figsize=(10, 5))

    barras = ax.bar(
        etiquetas,
        distribucion.values,
        color="#609CF2",
        width=0.75
    )

    # Agregar porcentajes encima de cada barra
    ax.bar_label(
        barras,
        labels=[f"{p:.1f}%" for p in porcentajes],
        padding=5,
        fontsize=12,
        fontweight="bold"
    )

    ax.set_title(
        "Distribución de hospitalizaciones por paciente",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel("Cantidad de hospitalizaciones")
    ax.set_ylabel("Cantidad de pacientes")

    # Ajustes estéticos
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_ylim(0, distribucion.max() * 1.15)

    plt.tight_layout()
    return fig


def graficar_recodificacion_readmitted(df):
    """Genera la figura de recodificacion readmitted."""
    # Distribución de las categorías originales
    frecuencias = df["readmitted"].value_counts()

    n_no = frecuencias["NO"]
    n_tardia = frecuencias[">30"]
    n_temprana = frecuencias["<30"]

    # Total de hospitalizaciones
    total = frecuencias.sum()

    # Porcentajes de las categorías originales
    p_no = n_no / total * 100
    p_tardia = n_tardia / total * 100
    p_temprana = n_temprana / total * 100

    # Porcentajes de las clases binarias
    p_clase_0 = (n_no + n_tardia) / total * 100
    p_clase_1 = p_temprana

    fig = go.Figure(go.Sankey(
        arrangement="fixed",

        node=dict(
            pad=25,
            thickness=22,
            line=dict(width=0),

            label=[
                f"NO ({p_no:.1f}%)",
                f">30 ({p_tardia:.1f}%)",
                f"<30 ({p_temprana:.1f}%)",
                f"Clase 0: Sin readmisión temprana ({p_clase_0:.1f}%)",
                f"Clase 1: Readmisión temprana ({p_clase_1:.1f}%)"
            ],

            color=[
                "#609CF2",
                "#8AB5F5",
                "#E28C48",
                "#609CF2",
                "#E28C48"
            ],

            x=[0.01, 0.01, 0.01, 0.65, 0.65],
            y=[0.25, 0.70, 0.95, 0.43, 0.95]
        ),

        link=dict(
            source=[0, 1, 2],
            target=[3, 3, 4],
            value=[n_no, n_tardia, n_temprana],

            color=[
                "rgba(96,156,242,0.35)",
                "rgba(138,181,245,0.35)",
                "rgba(226,140,72,0.45)"
            ]
        )
    ))

    fig.update_layout(
        title_text="Definición de la variable objetivo",
        font=dict(size=14, family="Arial"),
        width=1100,
        height=500,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=30, t=80, b=30)
    )
    return fig


def graficar_ventana_readmision_temprana():
    """Genera la figura de ventana readmision temprana."""

    fig, ax = plt.subplots(figsize=(12, 4))

    # Colores
    azul = "#609CF2"
    naranja = "#E28C48"
    gris = "#B8BEC6"

    # Bloques temporales
    ax.add_patch(Rectangle(
        (-25, 0), 25, 1,
        facecolor=azul, alpha=0.20
    ))

    ax.add_patch(Rectangle(
        (0, 0), 30, 1,
        facecolor=naranja, alpha=0.25
    ))

    ax.add_patch(Rectangle(
        (30, 0), 25, 1,
        facecolor=gris, alpha=0.25
    ))

    # Línea temporal
    ax.annotate(
        "",
        xy=(57, 0),
        xytext=(-25, 0),
        arrowprops=dict(
            arrowstyle="->",
            color="#444444",
            lw=1.5
        )
    )

    # Alta hospitalaria
    ax.axvline(
        x=0, ymin=0.25, ymax=0.85,
        color=azul, linewidth=2
    )

    # Límite de readmisión temprana
    ax.axvline(
        x=30, ymin=0.25, ymax=0.70,
        color="#777777", linestyle="--"
    )

    # Textos de los bloques
    ax.text(
        -12.5, 0.65, "Hospitalización",
        ha="center", fontsize=13, fontweight="bold"
    )

    ax.text(
        -12.5, 0.30, "Información disponible",
        ha="center", fontsize=11
    )

    ax.text(
        15, 0.65, "Readmisión temprana",
        ha="center", fontsize=13, fontweight="bold"
    )

    ax.text(
        15, 0.30, "Clase 1",
        ha="center", fontsize=12
    )

    ax.text(
        42.5, 0.65, "Readmisión no temprana",
        ha="center", fontsize=12, fontweight="bold"
    )

    ax.text(
        42.5, 0.30, "Clase 0",
        ha="center", fontsize=12
    )

    # Momento de predicción
    ax.text(
        0, 1.65, "Alta hospitalaria",
        ha="center", fontsize=14, fontweight="bold"
    )

    ax.text(
        0, 1.35, "Momento de predicción",
        ha="center", fontsize=12, color=azul
    )

    # Referencias temporales
    ax.text(0, -0.20, "Día 0", ha="center", fontsize=11)
    ax.text(30, -0.20, "Día 30", ha="center", fontsize=11)

    # Ventana de interés
    ax.plot(
        [0, 0, 30, 30],
        [-0.35, -0.45, -0.45, -0.35],
        color=naranja, linewidth=1.5
    )

    ax.text(
        15, -0.65, "Ventana de interés",
        ha="center", color=naranja,
        fontsize=12, fontweight="bold"
    )

    # Aclaración sobre la categoría NO
    ax.text(
        15, -1.05,
        "Sin readmisión registrada: Clase 0",
        ha="center", fontsize=11, color="#666666"
    )

    # Configuración estética
    ax.set_xlim(-27, 58)
    ax.set_ylim(-1.25, 1.95)
    ax.axis("off")

    plt.tight_layout()
    return fig


def graficar_resumen_cobertura_categorias(tabla_cobertura, medication_variables, administrative_variables):
    """Genera la figura de resumen cobertura categorias."""
    # Paleta de colores
    azul = "#609CF2"
    verde = "#48A69A"
    amarillo = "#D9B45C"
    gris = "#B8BEC6"
    texto = "#263238"

    con_catalogo = tabla_cobertura[
        "Categorías esperadas"
    ].notna()

    con_diferencias = con_catalogo & (
        tabla_cobertura["Categorías ausentes"].str.len().gt(0)
        | tabla_cobertura["Categorías inesperadas"].str.len().gt(0)
    )

    resumen_cobertura = pd.DataFrame({
        "Resultado": [
            "Coincidencia con el catálogo",
            "Diferencias con el catálogo",
            "Sin catálogo de referencia"
        ],
        "Variables": [
            (con_catalogo & ~con_diferencias).sum(),
            con_diferencias.sum(),
            (~con_catalogo).sum()
        ]
    })

    # Cantidad de variables según el resultado del análisis
    n_total = len(tabla_cobertura)
    n_con_catalogo = con_catalogo.sum()
    n_sin_catalogo = (~con_catalogo).sum()

    n_coincidencias = (con_catalogo & ~con_diferencias).sum()
    n_diferencias = con_diferencias.sum()

    # Variables con categorías ausentes
    con_ausentes = (
        con_catalogo
        & tabla_cobertura["Categorías ausentes"].str.len().gt(0)
    )

    # Variables con categorías inesperadas
    con_inesperadas = (
        con_catalogo
        & tabla_cobertura["Categorías inesperadas"].str.len().gt(0)
    )

    n_inesperadas = con_inesperadas.sum()

    # Medicamentos con categorías ausentes
    n_med_ausentes = (
        con_ausentes
        & tabla_cobertura["Variable"].isin(medication_variables)
    ).sum()

    # Variables administrativas con categorías ausentes
    n_admin_ausentes = (
        con_ausentes
        & tabla_cobertura["Variable"].isin(administrative_variables)
    ).sum()

    fig, ax = plt.subplots(figsize=(13, 9))

    def dibujar_nodo(x, y, ancho, alto, cantidad, etiqueta, color):

        rect = FancyBboxPatch(
            (x - ancho / 2, y - alto / 2),
            ancho,
            alto,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor=color,
            edgecolor="none",
            alpha=0.25,
            zorder=2
        )

        ax.add_patch(rect)

        ax.text(
            x, y + 0.18, str(cantidad),
            ha="center", va="center",
            fontsize=25,
            fontweight="bold",
            color=texto
        )

        ax.text(
            x, y - 0.23, etiqueta,
            ha="center", va="center",
            fontsize=12,
            fontweight="bold",
            color=texto
        )


    def conectar(x1, y1, x2, y2):

        punto_medio = (y1 + y2) / 2

        ax.plot(
            [x1, x1, x2, x2],
            [y1, punto_medio, punto_medio, y2],
            color="#9CA3AF",
            linewidth=1.5,
            zorder=1
        )


    # Nivel 1
    dibujar_nodo(
        7, 8, 4.2, 1.1,
        n_total, "Variables categóricas", azul
    )

    # Nivel 2
    dibujar_nodo(
        4.5, 6, 4, 1.1,
        n_con_catalogo, "Con catálogo de referencia", azul
    )

    dibujar_nodo(
        11, 6, 3.8, 1.1,
        n_sin_catalogo, "Sin catálogo de referencia", gris
    )

    # Nivel 3
    dibujar_nodo(
        2.3, 4, 4, 1.1,
        n_coincidencias, "Coincidencia completa", verde
    )

    dibujar_nodo(
        6.8, 4, 4, 1.1,
        n_diferencias, "Diferencias con el catálogo", amarillo
    )

    # Nivel 4
    dibujar_nodo(
        5, 2, 3.2, 1.1,
        n_med_ausentes, "Medicamentos", amarillo
    )

    dibujar_nodo(
        8.6, 2, 3.2, 1.1,
        n_admin_ausentes, "Administrativas", amarillo
    )

    # Conexiones
    conectar(7, 7.45, 4.5, 6.55)
    conectar(7, 7.45, 11, 6.55)

    conectar(4.5, 5.45, 2.3, 4.55)
    conectar(4.5, 5.45, 6.8, 4.55)

    conectar(6.8, 3.45, 5, 2.55)
    conectar(6.8, 3.45, 8.6, 2.55)

    # Aclaración sobre las variables sin catálogo
    ax.text(
        11, 5.15,
        "Solo se evalúa la\ncardinalidad observada",
        ha="center",
        va="top",
        fontsize=11,
        color=texto
    )

    # Aclaración sobre las categorías inesperadas
    mensaje = (
        "No se identificaron categorías inesperadas."
        if n_inesperadas == 0
        else f"{n_inesperadas} variables con categorías inesperadas."
    )

    ax.text(
        7, 0.6,
        mensaje,
        ha="center",
        fontsize=13,
        fontweight="bold",
        color=verde if n_inesperadas == 0 else amarillo
    )

    ax.set_title(
        "Evaluación de la cobertura de categorías",
        fontsize=20,
        fontweight="bold",
        pad=20
    )

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    plt.tight_layout()
    return fig


def graficar_cobertura_medicamentos(df_diabetic_data, medication_variables):
    """Genera la figura de cobertura medicamentos."""
    # Paleta de colores
    azul = "#609CF2"
    verde = "#48A69A"
    amarillo = "#D9B45C"
    gris = "#B8BEC6"
    texto = "#263238"

    categorias_medicamentos = ["No", "Steady", "Up", "Down"]

    matriz_medicamentos = pd.DataFrame(
        {
            categoria: [
                int(df_diabetic_data[medicamento].eq(categoria).any())
                for medicamento in medication_variables
            ]
            for categoria in categorias_medicamentos
        },
        index=medication_variables
    )

    # Ordenar los medicamentos de menor a mayor cobertura
    orden = (
        matriz_medicamentos
        .sum(axis=1)
        .sort_values(kind="stable")
        .index
    )

    matriz_medicamentos = matriz_medicamentos.loc[orden]

    # Identificar variables constantes
    medicamentos_constantes = [
        medicamento
        for medicamento in medication_variables
        if df_diabetic_data[medicamento].nunique(dropna=True) == 1
    ]

    fig, ax = plt.subplots(figsize=(9, 11))

    # Mapa de colores binario
    cmap = ListedColormap([amarillo, verde])

    ax.imshow(
        matriz_medicamentos.values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    n_filas, n_columnas = matriz_medicamentos.shape

    # Etiquetas de las categorías
    ax.set_xticks(np.arange(n_columnas))
    ax.set_xticklabels(
        matriz_medicamentos.columns,
        fontsize=12,
        fontweight="bold"
    )

    # Etiquetas de los medicamentos
    ax.set_yticks(np.arange(n_filas))
    ax.set_yticklabels(
        matriz_medicamentos.index,
        fontsize=11
    )

    # Ubicar las categorías en la parte superior
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=8)

    # Separación entre las celdas
    ax.set_xticks(
        np.arange(-0.5, n_columnas, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, n_filas, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=2
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        top=False,
        left=False
    )

    # Símbolos de presencia y ausencia
    for i in range(n_filas):
        for j in range(n_columnas):

            valor = matriz_medicamentos.iloc[i, j]

            ax.text(
                j, i,
                "✓" if valor == 1 else "–",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if valor == 1 else "#795D24"
            )

    # Cantidad de categorías observadas por medicamento
    for i, cantidad in enumerate(matriz_medicamentos.sum(axis=1)):

        ax.text(
            n_columnas - 0.15,
            i,
            f"{cantidad}/{n_columnas}",
            ha="left",
            va="center",
            fontsize=11,
            color=texto,
            clip_on=False
        )

    # Encabezado de cobertura
    ax.text(
        n_columnas - 0.15,
        -1,
        "Cobertura",
        ha="left",
        va="center",
        fontsize=11,
        fontweight="bold",
        clip_on=False
    )

    # Destacar las variables constantes
    for etiqueta in ax.get_yticklabels():

        if etiqueta.get_text() in medicamentos_constantes:
            etiqueta.set_fontweight("bold")

    # Leyenda
    leyenda = [
        Patch(facecolor=verde, label="Categoría observada"),
        Patch(facecolor=amarillo, label="Categoría ausente")
    ]

    ax.legend(
        handles=leyenda,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=2,
        frameon=False,
        fontsize=11
    )

    # Eliminar los bordes
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        "Cobertura de categorías de medicamentos",
        fontsize=17,
        fontweight="bold",
        pad=35
    )

    plt.tight_layout()
    return fig


def graficar_cobertura_administrativas(tabla_cobertura, administrative_variables):
    """Genera la figura de cobertura administrativas."""
    # Paleta de colores
    azul = "#609CF2"
    verde = "#48A69A"
    amarillo = "#D9B45C"
    gris = "#B8BEC6"
    texto = "#263238"

    tabla_administrativas = (
        tabla_cobertura
        .set_index("Variable")
        .loc[administrative_variables]
        .copy()
    )

    # Cantidad de categorías ausentes
    tabla_administrativas["Cantidad ausentes"] = (
        tabla_administrativas["Categorías ausentes"].str.len()
    )

    # Cantidad de categorías del catálogo que fueron observadas
    tabla_administrativas["Esperadas observadas"] = (
        tabla_administrativas["Categorías esperadas"]
        - tabla_administrativas["Cantidad ausentes"]
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    variables = tabla_administrativas.index

    observadas = tabla_administrativas[
        "Esperadas observadas"
    ].astype(int)

    ausentes = tabla_administrativas[
        "Cantidad ausentes"
    ].astype(int)

    esperadas = tabla_administrativas[
        "Categorías esperadas"
    ].astype(int)

    # Categorías observadas
    barras_observadas = ax.barh(
        variables,
        observadas,
        color=verde,
        height=0.55,
        label="Categorías observadas"
    )

    # Categorías ausentes
    barras_ausentes = ax.barh(
        variables,
        ausentes,
        left=observadas,
        color=amarillo,
        height=0.55,
        label="Categorías ausentes"
    )

    # Etiquetas de las categorías observadas
    ax.bar_label(
        barras_observadas,
        labels=[str(v) if v > 0 else "" for v in observadas],
        label_type="center",
        color="white",
        fontsize=12,
        fontweight="bold"
    )

    # Etiquetas de las categorías ausentes
    ax.bar_label(
        barras_ausentes,
        labels=[str(v) if v > 0 else "" for v in ausentes],
        label_type="center",
        color="#493A18",
        fontsize=12,
        fontweight="bold"
    )

    # Cantidad total de categorías esperadas
    for i, total in enumerate(esperadas):

        ax.text(
            total + 0.5,
            i,
            str(total),
            va="center",
            fontsize=12,
            fontweight="bold",
            color=texto
        )

    ax.set_title(
        "Cobertura de códigos administrativos",
        fontsize=17,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel("Cantidad de categorías")

    ax.set_xlim(0, esperadas.max() * 1.15)
    ax.invert_yaxis()

    # Mostrar únicamente valores enteros
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Estética de los ejes
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    # Leyenda
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False
    )

    plt.tight_layout()
    return fig


def graficar_distribucion_binaria_objetivo(df_diabetic_data):
    """Genera la figura de distribucion binaria objetivo."""
    from helpers.preprocesamiento import codificar_readmision_30_dias

    # Obtener la representación binaria de la variable objetivo
    df_objetivo = pd.DataFrame({
        "readmitted_binario": codificar_readmision_30_dias(
            df_diabetic_data["readmitted"]
        )
    })

    # Cantidad de hospitalizaciones por clase
    distribucion_binaria = (
        df_objetivo["readmitted_binario"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    # Porcentajes por clase
    porcentajes_binarios = (
        distribucion_binaria / distribucion_binaria.sum() * 100
    )

    # Cantidades absolutas
    n_clase_0 = distribucion_binaria.loc[0]
    n_clase_1 = distribucion_binaria.loc[1]

    # Porcentajes
    p_clase_0 = porcentajes_binarios.loc[0]
    p_clase_1 = porcentajes_binarios.loc[1]

    # Relación entre clases
    ratio = n_clase_0 / n_clase_1

    # Colores
    azul = "#609CF2"
    naranja = "#E28C48"
    texto = "#263238"
    gris = "#B8BEC6"

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")


    # Funciones para formatear los valores
    def formato_cantidad(valor):
        return f"{valor:,.0f}".replace(",", ".")


    def formato_porcentaje(valor):
        return f"{valor:.2f}".replace(".", ",") + " %"


    # Función para dibujar el ícono de un hospital
    def dibujar_hospital(x, y, color, ancho=0.8, alto=1.05):

        # Edificio
        edificio = FancyBboxPatch(
            (x, y),
            ancho,
            alto,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=color,
            edgecolor="none"
        )

        ax.add_patch(edificio)

        # Ventana superior
        ax.add_patch(Rectangle(
            (x + ancho * 0.25, y + alto * 0.78),
            ancho * 0.5,
            alto * 0.08,
            color="white",
            alpha=0.85
        ))

        # Cruz: segmento horizontal
        ax.add_patch(Rectangle(
            (x + ancho * 0.25, y + alto * 0.48),
            ancho * 0.5,
            alto * 0.09,
            color="white",
            alpha=0.9
        ))

        # Cruz: segmento vertical
        ax.add_patch(Rectangle(
            (x + ancho * 0.44, y + alto * 0.33),
            ancho * 0.12,
            alto * 0.39,
            color="white",
            alpha=0.9
        ))

        # Puerta
        ax.add_patch(Rectangle(
            (x + ancho * 0.37, y),
            ancho * 0.26,
            alto * 0.2,
            color="white",
            alpha=0.85
        ))


    # Título
    ax.text(
        0.3, 5.7,
        "Distribución binaria de la variable objetivo",
        fontsize=20,
        fontweight="bold",
        color=texto
    )

    # Clase 0
    ax.text(
        0.3, 5.05,
        "Clase 0 — Sin readmisión temprana",
        fontsize=12,
        color=texto
    )

    ax.text(
        0.3, 4.55,
        formato_cantidad(n_clase_0),
        fontsize=28,
        fontweight="bold",
        color=azul
    )

    ax.text(
        0.3, 4.15,
        f"{formato_porcentaje(p_clase_0)} · Clase mayoritaria",
        fontsize=11,
        color=texto
    )

    # Clase 1
    ax.text(
        6.2, 5.05,
        "Clase 1 — Con readmisión temprana",
        fontsize=12,
        color=texto
    )

    ax.text(
        6.2, 4.55,
        formato_cantidad(n_clase_1),
        fontsize=28,
        fontweight="bold",
        color=naranja
    )

    ax.text(
        6.2, 4.15,
        f"{formato_porcentaje(p_clase_1)} · Clase minoritaria",
        fontsize=11,
        color=texto
    )

    # Barra proporcional
    inicio_barra = 0.3
    ancho_barra = 11.4
    alto_barra = 0.38
    y_barra = 3.5

    ancho_clase_0 = ancho_barra * p_clase_0 / 100
    ancho_clase_1 = ancho_barra * p_clase_1 / 100

    ax.add_patch(Rectangle(
        (inicio_barra, y_barra),
        ancho_clase_0,
        alto_barra,
        facecolor=azul,
        edgecolor="none"
    ))

    ax.add_patch(Rectangle(
        (inicio_barra + ancho_clase_0, y_barra),
        ancho_clase_1,
        alto_barra,
        facecolor=naranja,
        edgecolor="none"
    ))

    # Línea divisoria
    ax.plot(
        [0.3, 11.7],
        [3.15, 3.15],
        color=gris,
        linewidth=1,
        alpha=0.6
    )

    # Subtítulo del pictograma
    ax.text(
        0.3, 2.75,
        "Relación aproximada entre las hospitalizaciones de cada clase",
        fontsize=12,
        color=texto
    )

    # Cantidad de íconos según la relación entre clases
    n_iconos_clase_0 = round(ratio)
    n_iconos_clase_1 = 1

    n_iconos = n_iconos_clase_0 + n_iconos_clase_1

    # Dimensiones y separación de los íconos
    separacion = 0.18
    ancho_icono = min(
        0.85,
        (10.8 - separacion * (n_iconos - 1)) / n_iconos
    )

    ancho_total = (
        n_iconos * ancho_icono
        + (n_iconos - 1) * separacion
    )

    x_inicial = (12 - ancho_total) / 2
    y_iconos = 1.3

    # Hospitales correspondientes a la clase 0
    for i in range(n_iconos_clase_0):

        x = x_inicial + i * (ancho_icono + separacion)

        dibujar_hospital(
            x, y_iconos,
            color=azul,
            ancho=ancho_icono
        )

    # Hospital correspondiente a la clase 1
    x_clase_1 = (
        x_inicial
        + n_iconos_clase_0 * (ancho_icono + separacion)
    )

    dibujar_hospital(
        x_clase_1,
        y_iconos,
        color=naranja,
        ancho=ancho_icono
    )

    # Etiquetas debajo de los íconos
    centro_clase_0 = (
        x_inicial
        + (
            n_iconos_clase_0 * ancho_icono
            + (n_iconos_clase_0 - 1) * separacion
        ) / 2
    )

    ax.text(
        centro_clase_0, 0.95,
        f"{n_iconos_clase_0} sin readmisión temprana",
        ha="center",
        fontsize=13,
        color=texto
    )

    ax.text(
        x_clase_1 + ancho_icono / 2, 0.95,
        "1 con",
        ha="center",
        fontsize=13,
        color=texto
    )

    # Aclaración
    ax.text(
        6, 0.3,
        "Conjunto de entrenamiento · Unidad de observación: hospitalización",
        ha="center",
        fontsize=10,
        color="#64748B"
    )

    plt.tight_layout()
    return fig


def graficar_analisis_asociacion_variables():
    """Genera la figura de analisis asociacion variables."""
    # ==========================================================
    # DATOS
    # ==========================================================

    datos = {
        "Medida de asociación": [
            "Spearman",
            "Kendall τ-b",
            "V de Cramér",
            "Eta cuadrado (η²)",
            "Phi (φ)",
            "Punto-biserial"
        ],
        "Variables analizadas": [
            "Numéricas – Numéricas",
            "Numéricas – Numéricas\n"
            "Ordinales – Ordinales\n"
            "Ordinales – Numéricas",
            "Nominales – Nominales\n"
            "Nominales – Ordinales\n"
            "Nominales – Binarias\n"
            "Ordinales – Binarias",
            "Nominales – Numéricas",
            "Binarias – Binarias",
            "Binarias – Numéricas"
        ]
    }

    df_medidas = pd.DataFrame(datos)

    # ==========================================================
    # CONFIGURACIÓN GENERAL
    # ==========================================================

    # Paleta de colores
    COLOR_PRINCIPAL = "#157D80"
    COLOR_CLARO = "#EAF3F3"
    COLOR_BLANCO = "#FFFFFF"
    COLOR_TEXTO = "#243746"
    COLOR_SECUNDARIO = "#64748B"

    # Figura dividida en tres secciones
    fig = plt.figure(figsize=(11, 12))

    gs = fig.add_gridspec(
        3, 1,
        height_ratios=[5, 2.5, 3.5],
        hspace=0.25
    )

    ax_tabla = fig.add_subplot(gs[0])
    ax_asociaciones = fig.add_subplot(gs[1])
    ax_conclusiones = fig.add_subplot(gs[2])

    for ax in [ax_tabla, ax_asociaciones, ax_conclusiones]:
        ax.axis("off")

    fig.suptitle(
        "Análisis de asociación entre variables",
        fontsize=23,
        fontweight="bold",
        color=COLOR_TEXTO,
        y=0.98
    )

    # ==========================================================
    # SECCIÓN 1: MEDIDAS DE ASOCIACIÓN
    # ==========================================================

    ax_tabla.set_title(
        "Medidas de asociación utilizadas",
        fontsize=16,
        fontweight="bold",
        color=COLOR_PRINCIPAL,
        loc="left",
        pad=15
    )

    tabla = ax_tabla.table(
        cellText=df_medidas.values,
        colLabels=df_medidas.columns,
        colWidths=[0.35, 0.65],
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1]
    )

    tabla.auto_set_font_size(False)
    tabla.set_fontsize(12)

    # Alturas según el contenido de cada fila
    alturas = [0.10, 0.10, 0.22, 0.28, 0.10, 0.10, 0.10]

    for (fila, columna), celda in tabla.get_celld().items():

        celda.set_edgecolor(COLOR_BLANCO)
        celda.set_linewidth(2)
        celda.set_height(alturas[fila])
        celda.PAD = 0.05

        if fila == 0:

            celda.set_facecolor(COLOR_PRINCIPAL)

            celda.set_text_props(
                color=COLOR_BLANCO,
                weight="bold"
            )

        else:

            celda.set_facecolor(
                COLOR_CLARO if fila % 2 == 1 else COLOR_BLANCO
            )

            celda.set_text_props(
                color=COLOR_TEXTO,
                weight="bold" if columna == 0 else "normal"
            )

    # ==========================================================
    # SECCIÓN 2: PRINCIPALES ASOCIACIONES CON EL OBJETIVO
    # ==========================================================

    ax_asociaciones.set_xlim(0, 1)
    ax_asociaciones.set_ylim(0, 1)

    ax_asociaciones.set_title(
        "Principales asociaciones con la readmisión temprana",
        fontsize=16,
        fontweight="bold",
        color=COLOR_PRINCIPAL,
        loc="left",
        pad=15
    )


    def dibujar_indicador(ax, x, titulo, valor, medida):

        ancho = 0.48
        alto = 0.72
        y = 0.20

        # Recuadro
        rect = FancyBboxPatch(
            (x, y),
            ancho,
            alto,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=COLOR_CLARO,
            edgecolor="none"
        )

        ax.add_patch(rect)

        # Título del indicador
        ax.text(
            x + 0.025,
            y + alto * 0.78,
            titulo,
            fontsize=13,
            fontweight="bold",
            color=COLOR_TEXTO,
            va="center"
        )

        # Valor del coeficiente
        ax.text(
            x + 0.025,
            y + alto * 0.43,
            f"{valor:.3f}",
            fontsize=34,
            fontweight="bold",
            color=COLOR_PRINCIPAL,
            va="center"
        )

        # Medida de asociación utilizada
        ax.text(
            x + 0.025,
            y + alto * 0.13,
            medida,
            fontsize=11,
            color=COLOR_SECUNDARIO,
            va="center"
        )


    # Indicador 1
    dibujar_indicador(
        ax_asociaciones,
        x=0.01,
        titulo="Hospitalizaciones previas",
        valor=0.171,
        medida="Punto-biserial"
    )

    # Indicador 2
    dibujar_indicador(
        ax_asociaciones,
        x=0.51,
        titulo="Condiciones del alta",
        valor=0.119,
        medida="V de Cramér"
    )

    # Aclaración metodológica
    ax_asociaciones.text(
        0.5, 0.06,
        "Coeficientes correspondientes a medidas diferentes; "
        "no son directamente comparables.",
        ha="center",
        va="center",
        fontsize=10,
        fontstyle="italic",
        color=COLOR_SECUNDARIO
    )

    # ==========================================================
    # SECCIÓN 3: CONCLUSIONES GENERALES
    # ==========================================================

    ax_conclusiones.set_xlim(0, 1)
    ax_conclusiones.set_ylim(0, 1)

    ax_conclusiones.set_title(
        "Conclusiones generales",
        fontsize=16,
        fontweight="bold",
        color=COLOR_PRINCIPAL,
        loc="left",
        pad=15
    )

    conclusiones = [
        (
            "Redundancia",
            "No se identificaron asociaciones suficientes "
            "para justificar nuevas exclusiones de variables."
        ),
        (
            "Asociación con el objetivo",
            "Asociaciones individuales generalmente bajas. "
            "Se destacan las hospitalizaciones previas "
            "y las condiciones del alta."
        ),
        (
            "Limitaciones",
            "Escasa disponibilidad de algunos datos y "
            "exclusión de variables de elevada cardinalidad "
            "en determinados análisis."
        ),
        (
            "Selección de variables",
            "El notebook 6 selecciona por información mutua ajustada "
            "y controla la redundancia en la cohorte elegible."
        )
    ]

    # Posiciones de los cuatro recuadros
    posiciones = [
        (0.01, 0.52),
        (0.51, 0.52),
        (0.01, 0.02),
        (0.51, 0.02)
    ]

    ancho = 0.48
    alto = 0.45

    for (titulo, descripcion), (x, y) in zip(
        conclusiones, posiciones
    ):

        # Recuadro
        rect = FancyBboxPatch(
            (x, y),
            ancho,
            alto,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=COLOR_CLARO,
            edgecolor="none"
        )

        ax_conclusiones.add_patch(rect)

        # Título de la conclusión
        ax_conclusiones.text(
            x + 0.025,
            y + alto - 0.045,
            titulo,
            fontsize=13,
            fontweight="bold",
            color=COLOR_PRINCIPAL,
            va="top"
        )

        # Descripción
        ax_conclusiones.text(
            x + 0.025,
            y + alto - 0.14,
            fill(descripcion, width=45),
            fontsize=11,
            color=COLOR_TEXTO,
            va="top",
            linespacing=1.4
        )

    # ==========================================================
    # AJUSTES FINALES Y EXPORTACIÓN
    # ==========================================================

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.92,
        bottom=0.03
    )

    # Exportar en formato SVG y PNG
    return fig


def graficar_analisis_datos_faltantes():
    """Genera la figura de analisis datos faltantes."""
    # ==========================================================
    # CONFIGURACIÓN GENERAL
    # ==========================================================

    COLOR_PRINCIPAL = "#157D80"
    COLOR_CLARO = "#EAF3F3"
    COLOR_TEXTO = "#243746"
    COLOR_SECUNDARIO = "#64748B"

    AZUL = "#609CF2"
    AMARILLO = "#D9B45C"
    GRIS = "#B8BEC6"
    BLANCO = "#FFFFFF"

    fig = plt.figure(figsize=(13, 19))

    gs = fig.add_gridspec(
        5, 1,
        height_ratios=[1.1, 4.5, 1.7, 4.0, 5.0],
        hspace=0.50
    )

    ax_resumen = fig.add_subplot(gs[0])
    ax_faltantes = fig.add_subplot(gs[1])
    ax_laboratorio = fig.add_subplot(gs[2])
    ax_patrones = fig.add_subplot(gs[3])
    ax_tratamiento = fig.add_subplot(gs[4])

    fig.suptitle(
        "Análisis de datos faltantes",
        fontsize=25,
        fontweight="bold",
        color=COLOR_TEXTO,
        y=0.985
    )

    fig.text(
        0.5, 0.956,
        "Conjunto de entrenamiento · 81.413 hospitalizaciones",
        ha="center",
        fontsize=12,
        color=COLOR_SECUNDARIO
    )


    def titulo_seccion(ax, titulo):
        ax.set_title(
            titulo,
            fontsize=16,
            fontweight="bold",
            color=COLOR_PRINCIPAL,
            loc="left",
            pad=15
        )


    def limpiar_ejes(ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)


    # ==========================================================
    # 1. RESUMEN GENERAL
    # ==========================================================

    ax_resumen.axis("off")

    indicadores = [
        (11, "Variables con faltantes", COLOR_PRINCIPAL),
        (7, "Faltantes explícitos", AZUL),
        (4, "Faltantes codificados", AMARILLO)
    ]

    for i, (cantidad, etiqueta, color) in enumerate(indicadores):

        x = i / 3 + 0.01

        ax_resumen.add_patch(
            FancyBboxPatch(
                (x, 0.05), 0.31, 0.9,
                boxstyle="round,pad=0.008,rounding_size=0.025",
                facecolor=color,
                edgecolor="none",
                alpha=0.12,
                transform=ax_resumen.transAxes
            )
        )

        ax_resumen.text(
            x + 0.155, 0.62,
            str(cantidad),
            ha="center",
            va="center",
            fontsize=30,
            fontweight="bold",
            color=color
        )

        ax_resumen.text(
            x + 0.155, 0.23,
            etiqueta,
            ha="center",
            va="center",
            fontsize=12,
            color=COLOR_TEXTO
        )


    # ==========================================================
    # 2. CUANTIFICACIÓN DE FALTANTES
    # ==========================================================

    datos_faltantes = pd.DataFrame({
        "Variable": [
            "weight",
            "medical_specialty",
            "payer_code",
            "admission_type_id",
            "admission_source_id",
            "discharge_disposition_id",
            "race",
            "diag_3",
            "diag_2",
            "diag_1",
            "gender"
        ],
        "Explícitos": [
            78886, 39769, 32251, 0, 0, 0,
            1798, 1157, 295, 16, 0
        ],
        "Codificados": [
            0, 0, 0, 8334, 5653, 3727,
            0, 0, 0, 0, 2
        ]
    })

    n_train = 81413

    datos_faltantes["Explícitos (%)"] = (
        datos_faltantes["Explícitos"] / n_train * 100
    )

    datos_faltantes["Codificados (%)"] = (
        datos_faltantes["Codificados"] / n_train * 100
    )

    datos_faltantes["Total (%)"] = (
        datos_faltantes["Explícitos (%)"]
        + datos_faltantes["Codificados (%)"]
    )

    datos_faltantes = datos_faltantes.sort_values(
        "Total (%)",
        ascending=False
    )

    ax_faltantes.barh(
        datos_faltantes["Variable"],
        datos_faltantes["Explícitos (%)"],
        color=AZUL,
        height=0.65,
        label="Faltantes explícitos"
    )

    ax_faltantes.barh(
        datos_faltantes["Variable"],
        datos_faltantes["Codificados (%)"],
        left=datos_faltantes["Explícitos (%)"],
        color=AMARILLO,
        height=0.65,
        label="Faltantes codificados"
    )

    for i, porcentaje in enumerate(datos_faltantes["Total (%)"]):

        # Conservar tres decimales para porcentajes muy pequeños
        etiqueta = (
            f"{porcentaje:.3f}%"
            if porcentaje < 0.1
            else f"{porcentaje:.2f}%"
        )

        ax_faltantes.text(
            porcentaje + 1.2,
            i,
            etiqueta,
            va="center",
            fontsize=10,
            color=COLOR_TEXTO
        )

    ax_faltantes.invert_yaxis()
    ax_faltantes.set_xlim(0, 110)
    ax_faltantes.set_xticks(np.arange(0, 101, 20))

    ax_faltantes.xaxis.set_major_formatter(
        PercentFormatter(100)
    )

    ax_faltantes.grid(
        axis="x",
        linestyle="--",
        alpha=0.2
    )

    ax_faltantes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False
    )

    limpiar_ejes(ax_faltantes)

    titulo_seccion(
        ax_faltantes,
        "Cuantificación de valores faltantes"
    )


    # ==========================================================
    # 3. DISPONIBILIDAD DE RESULTADOS DE LABORATORIO
    # ==========================================================

    laboratorio = pd.DataFrame({
        "Variable": [
            "max_glu_serum",
            "A1Cresult"
        ],
        "No disponible": [
            94.8,
            83.3
        ]
    })

    laboratorio["Disponible"] = (
        100 - laboratorio["No disponible"]
    )

    barras_no_disponibles = ax_laboratorio.barh(
        laboratorio["Variable"],
        laboratorio["No disponible"],
        color=GRIS,
        height=0.5,
        label="Resultado no disponible"
    )

    barras_disponibles = ax_laboratorio.barh(
        laboratorio["Variable"],
        laboratorio["Disponible"],
        left=laboratorio["No disponible"],
        color=COLOR_PRINCIPAL,
        height=0.5,
        label="Resultado disponible"
    )

    ax_laboratorio.bar_label(
        barras_no_disponibles,
        labels=[
            f"{v:.1f}%"
            for v in laboratorio["No disponible"]
        ],
        label_type="center",
        fontsize=12,
        fontweight="bold",
        color=COLOR_TEXTO
    )

    ax_laboratorio.bar_label(
        barras_disponibles,
        labels=[
            f"{v:.1f}%"
            for v in laboratorio["Disponible"]
        ],
        label_type="center",
        fontsize=10,
        fontweight="bold",
        color=BLANCO
    )

    ax_laboratorio.invert_yaxis()
    ax_laboratorio.set_xlim(0, 100)
    ax_laboratorio.set_xticks([])

    ax_laboratorio.spines[:].set_visible(False)
    ax_laboratorio.tick_params(axis="y", length=0)

    ax_laboratorio.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False
    )

    titulo_seccion(
        ax_laboratorio,
        "Disponibilidad de resultados de laboratorio"
    )


    # ==========================================================
    # 4. PRINCIPALES PATRONES DE AUSENCIA
    # ==========================================================

    ax_patrones.axis("off")
    ax_patrones.set_xlim(0, 1)
    ax_patrones.set_ylim(0, 1)

    titulo_seccion(
        ax_patrones,
        "Principales patrones de ausencia identificados"
    )

    patrones = [
        (
            "Ausencia de\nadmission_type_id",
            "Ausencia de\nadmission_source_id",
            "φ = 0.66",
            "Posible proceso de registro común"
        ),
        (
            "Ausencia de\npayer_code",
            "medical_specialty",
            "V = 0.408",
            "Disponibilidad según la especialidad médica"
        ),
        (
            "Ausencia de\ndiag_2",
            "Ausencia de\ndiag_3",
            "φ = 0.39",
            "Posible ausencia estructural"
        ),
        (
            "Ausencia de\ndiag_3",
            "number_diagnoses",
            "η² = 0.102",
            "Evidencia complementaria de ausencia estructural"
        )
    ]

    for i, (
        variable_1,
        variable_2,
        valor,
        descripcion
    ) in enumerate(patrones):

        y = 0.87 - i * 0.225

        # Recuadros correspondientes a las variables
        for x, variable in [
            (0.02, variable_1),
            (0.68, variable_2)
        ]:

            ax_patrones.add_patch(
                FancyBboxPatch(
                    (x, y - 0.055),
                    0.30,
                    0.13,
                    boxstyle="round,pad=0.008,rounding_size=0.015",
                    facecolor=COLOR_CLARO,
                    edgecolor="none"
                )
            )

            ax_patrones.text(
                x + 0.15,
                y + 0.01,
                variable,
                ha="center",
                va="center",
                fontsize=11,
                color=COLOR_TEXTO
            )

        # Línea de conexión
        ax_patrones.plot(
            [0.32, 0.68],
            [y, y],
            color=COLOR_PRINCIPAL,
            linewidth=2
        )

        # Coeficiente de asociación
        ax_patrones.text(
            0.5,
            y + 0.045,
            valor,
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color=COLOR_PRINCIPAL
        )

        # Interpretación de la asociación
        ax_patrones.text(
            0.5,
            y - 0.045,
            descripcion,
            ha="center",
            va="top",
            fontsize=10,
            color=COLOR_SECUNDARIO
        )

    ax_patrones.text(
        0.5, 0.015,
        "La asociación de los indicadores con la readmisión fue pequeña. "
        "El análisis por paciente de race se detalla en el notebook 3.",
        ha="center",
        va="center",
        fontsize=10,
        fontstyle="italic",
        color=COLOR_SECUNDARIO
    )


    # ==========================================================
    # 5. CARACTERIZACIÓN DE LOS MECANISMOS DE AUSENCIA
    # ==========================================================

    ax_tratamiento.axis("off")
    ax_tratamiento.set_xlim(0, 1)
    ax_tratamiento.set_ylim(0, 1)

    titulo_seccion(
        ax_tratamiento,
        "Mecanismos de ausencia y tratamiento aplicado"
    )

    mecanismos = [
        (7, "Compatible con MAR", COLOR_PRINCIPAL),
        (2, "Parcialmente estructural", AZUL),
        (2, "Indeterminado", GRIS)
    ]

    for i, (cantidad, etiqueta, color) in enumerate(mecanismos):

        x = i / 3 + 0.01

        ax_tratamiento.add_patch(
            FancyBboxPatch(
                (x, 0.80),
                0.31,
                0.18,
                boxstyle="round,pad=0.008,rounding_size=0.02",
                facecolor=color,
                edgecolor="none",
                alpha=0.18
            )
        )

        ax_tratamiento.text(
            x + 0.155,
            0.92,
            str(cantidad),
            ha="center",
            va="center",
            fontsize=25,
            fontweight="bold",
            color=COLOR_TEXTO
        )

        ax_tratamiento.text(
            x + 0.155,
            0.84,
            etiqueta,
            ha="center",
            va="center",
            fontsize=11,
            color=COLOR_TEXTO
        )

    ax_tratamiento.text(
        0.5, 0.755,
        "Los mecanismos constituyen hipótesis, "
        "no identificaciones concluyentes.",
        ha="center",
        va="center",
        fontsize=10,
        fontstyle="italic",
        color=COLOR_SECUNDARIO
    )


    # ==========================================================
    # 6. PROPUESTAS DE TRATAMIENTO CON ÍCONOS
    # ==========================================================

    tratamientos = [
        ("funnel-x", "Excluir weight", "Solo el 3,10 % de los encuentros de train tiene peso registrado."),
        ("tag", "Imputar especialidad y financiador con MICE",
         "Primero se agrupan en Otros las categorías raras observadas en train."),
        ("git-branch", "Distinguir faltantes administrativos y diagnósticos",
         "Desconocido para el dato ausente. No aplica para el diagnóstico estructural."),
        ("flask-conical", "Conservar la disponibilidad del laboratorio",
         "A1Cresult y max_glu_serum aportan un rango ordinal y un indicador de medición."),
        ("search", "Recuperar race y completar gender",
         "race usa historia previa o Desconocido. gender usa la moda de train."),
    ]

    ALTO_RECUADRO = 0.115
    SEPARACION_RECUADROS = 0.025
    ZOOM_ICONOS = 0.18

    for i, (icono, estrategia, variables) in enumerate(tratamientos):

        y = 0.60 - i * (
            ALTO_RECUADRO + SEPARACION_RECUADROS
        )

        # Recuadro de fondo
        ax_tratamiento.add_patch(
            FancyBboxPatch(
                (0.01, y),
                0.98,
                ALTO_RECUADRO,
                boxstyle="round,pad=0.005,rounding_size=0.01",
                facecolor=COLOR_CLARO if i % 2 == 0 else BLANCO,
                edgecolor="none"
            )
        )

        # Ícono de Lucide
        agregar_icono(
            ax_tratamiento,
            nombre=icono,
            x=0.045,
            y=y + ALTO_RECUADRO / 2,
            color=COLOR_PRINCIPAL,
            zoom=ZOOM_ICONOS,
            grosor=1.8
        )

        # Título de la estrategia
        ax_tratamiento.text(
            0.09,
            y + ALTO_RECUADRO * 0.70,
            estrategia,
            fontsize=12,
            fontweight="bold",
            color=COLOR_PRINCIPAL,
            va="center"
        )

        # Variables involucradas
        ax_tratamiento.text(
            0.09,
            y + ALTO_RECUADRO * 0.27,
            variables,
            fontsize=11,
            color=COLOR_TEXTO,
            va="center"
        )


    # ==========================================================
    # 7. AJUSTES FINALES Y EXPORTACIÓN
    # ==========================================================

    fig.subplots_adjust(
        left=0.20,
        right=0.96,
        top=0.925,
        bottom=0.025
    )
    return fig


def graficar_analisis_valores_extremos():
    """Genera la figura de analisis valores extremos."""



    # ==========================================================
    # CONFIGURACIÓN GENERAL
    # ==========================================================

    COLOR_PRINCIPAL = "#157D80"
    COLOR_CLARO = "#EAF3F3"
    COLOR_TEXTO = "#243746"
    COLOR_SECUNDARIO = "#64748B"

    AZUL = "#609CF2"
    AMARILLO = "#D9B45C"
    GRIS = "#B8BEC6"
    BLANCO = "#FFFFFF"
    NARANJA = "#E28C48"
    ROJO = "#B74A35"

    ZOOM_ICONOS_RESUMEN = 0.18
    ZOOM_ICONOS_ESTRATEGIAS = 0.12
    ZOOM_ICONOS_CONCLUSION = 0.15

    n_train = 81413
    n_readmisiones = 9023

    tasa_general = n_readmisiones / n_train * 100


    # ==========================================================
    # ESTRUCTURA DE LA FIGURA
    # ==========================================================

    fig = plt.figure(figsize=(13, 20))

    gs = fig.add_gridspec(
        9, 1,
        height_ratios=[
            1.3,   # Indicadores generales
            3.8,   # Detección de outliers
            0.35,  # Aclaración sobre IQR
            4.0,   # Dumbbell plot
            0.45,  # Leyenda
            0.9,   # Indicador 2.6x
            3.2,   # Transformación logarítmica
            3.6,   # Estrategias de tratamiento
            0.9    # Conclusión general
        ],
        hspace=0.35
    )

    ax_resumen = fig.add_subplot(gs[0])
    ax_outliers = fig.add_subplot(gs[1])
    ax_nota_iqr = fig.add_subplot(gs[2])
    ax_readmision = fig.add_subplot(gs[3])
    ax_leyenda = fig.add_subplot(gs[4])
    ax_ratio = fig.add_subplot(gs[5])
    ax_log = fig.add_subplot(gs[6])
    ax_estrategias = fig.add_subplot(gs[7])
    ax_conclusion = fig.add_subplot(gs[8])

    # Márgenes generales
    MARGEN_IZQUIERDO = 0.20
    MARGEN_DERECHO = 0.96

    CENTRO_CONTENIDO = (
        MARGEN_IZQUIERDO + MARGEN_DERECHO
    ) / 2

    fig.suptitle(
        "Análisis de valores extremos",
        fontsize=25,
        fontweight="bold",
        color=COLOR_TEXTO,
        x=CENTRO_CONTENIDO,
        y=0.985
    )

    fig.text(
        CENTRO_CONTENIDO,
        0.962,
        f"Conjunto de entrenamiento · "
        f"{n_train:,} hospitalizaciones".replace(",", "."),
        ha="center",
        fontsize=12,
        color=COLOR_SECUNDARIO
    )


    # ==========================================================
    # FUNCIONES AUXILIARES
    # ==========================================================

    def titulo_seccion(ax, titulo):

        ax.set_title(
            titulo,
            fontsize=16,
            fontweight="bold",
            color=COLOR_PRINCIPAL,
            loc="left",
            pad=12
        )


    def limpiar_ejes(ax):

        ax.spines[["top", "right", "left"]].set_visible(False)

        ax.tick_params(
            axis="y",
            length=0,
            labelsize=10,
            colors=COLOR_TEXTO
        )

        ax.tick_params(
            axis="x",
            labelsize=10,
            colors=COLOR_SECUNDARIO
        )

        ax.spines["bottom"].set_color(GRIS)

        ax.set_axisbelow(True)


    def preparar_eje_informativo(ax):

        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)


    # ==========================================================
    # 1. RESUMEN GENERAL
    # ==========================================================

    preparar_eje_informativo(ax_resumen)

    indicadores = [
        (
            "chart-no-axes-combined",
            "8/8",
            "Variables con valores fuera\n"
            "de las cercas de Tukey"
        ),
        (
            "shield-check",
            "0",
            "Observaciones fuera\n"
            "del dominio evaluado"
        )
    ]

    for i, (icono, cantidad, etiqueta) in enumerate(indicadores):

        x = i * 0.50 + 0.01

        # Recuadro de fondo
        ax_resumen.add_patch(
            FancyBboxPatch(
                (x, 0.04),
                0.48,
                0.92,
                boxstyle="round,pad=0.005,rounding_size=0.02",
                facecolor=COLOR_CLARO,
                edgecolor="none"
            )
        )

        # Ícono
        agregar_icono(
            ax_resumen,
            nombre=icono,
            x=x + 0.075,
            y=0.50,
            color=COLOR_PRINCIPAL,
            zoom=ZOOM_ICONOS_RESUMEN,
            grosor=1.8
        )

        # Indicador numérico
        ax_resumen.text(
            x + 0.28,
            0.69,
            cantidad,
            ha="center",
            va="center",
            fontsize=29,
            fontweight="bold",
            color=COLOR_PRINCIPAL
        )

        # Descripción
        ax_resumen.text(
            x + 0.28,
            0.28,
            etiqueta,
            ha="center",
            va="center",
            fontsize=11,
            color=COLOR_TEXTO
        )


    # ==========================================================
    # 2. DETECCIÓN DE VALORES EXTREMOS
    # ==========================================================

    datos_outliers = pd.DataFrame({
        "Variable": [
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "num_procedures",
            "num_medications",
            "time_in_hospital",
            "number_diagnoses",
            "num_lab_procedures"
        ],
        "Porcentaje": [
            16.43,
            11.14,
            6.95,
            4.87,
            2.52,
            2.22,
            0.28,
            0.15
        ],
        "IQR cero": [
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False
        ]
    })

    datos_outliers = datos_outliers.sort_values(
        "Porcentaje",
        ascending=False
    )

    datos_outliers["Etiqueta"] = np.where(
        datos_outliers["IQR cero"],
        datos_outliers["Variable"] + " *",
        datos_outliers["Variable"]
    )

    colores_outliers = np.where(
        datos_outliers["IQR cero"],
        AMARILLO,
        COLOR_PRINCIPAL
    )

    barras = ax_outliers.barh(
        datos_outliers["Etiqueta"],
        datos_outliers["Porcentaje"],
        color=colores_outliers,
        height=0.62
    )

    ax_outliers.bar_label(
        barras,
        labels=[
            f"{valor:.2f}%"
            for valor in datos_outliers["Porcentaje"]
        ],
        padding=5,
        fontsize=11,
        color=COLOR_TEXTO
    )

    ax_outliers.invert_yaxis()

    ax_outliers.set_xlim(0, 19)
    ax_outliers.set_xticks(np.arange(0, 19, 3))

    ax_outliers.xaxis.set_major_formatter(
        PercentFormatter(100, decimals=0)
    )

    ax_outliers.grid(
        axis="x",
        linestyle="--",
        alpha=0.18
    )

    limpiar_ejes(ax_outliers)

    titulo_seccion(
        ax_outliers,
        "Detección de valores extremos mediante cercas de Tukey"
    )


    # ==========================================================
    # 3. ACLARACIÓN SOBRE EL IQR
    # ==========================================================

    preparar_eje_informativo(ax_nota_iqr)

    ax_nota_iqr.text(
        0,
        0.5,
        "* Rango intercuartílico igual a cero: todos los conteos "
        "positivos quedan fuera de las cercas.",
        fontsize=10,
        fontstyle="italic",
        color=COLOR_SECUNDARIO,
        va="center"
    )


    # ==========================================================
    # 4. RELACIÓN CON LA READMISIÓN TEMPRANA
    # ==========================================================

    datos_readmision = pd.DataFrame({
        "Variable": [
            "number_inpatient",
            "number_emergency",
            "number_outpatient",
            "num_medications",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "number_diagnoses"
        ],
        "Dentro de las cercas": [
            9.98,
            10.38,
            10.55,
            11.04,
            11.05,
            11.08,
            11.17,
            11.09
        ],
        "Fuera de las cercas": [
            25.92,
            16.67,
            13.81,
            12.57,
            12.60,
            11.48,
            9.44,
            7.39
        ]
    })

    datos_readmision["Diferencia"] = (
        datos_readmision["Fuera de las cercas"]
        - datos_readmision["Dentro de las cercas"]
    )

    datos_readmision = datos_readmision.sort_values(
        "Diferencia",
        ascending=False
    ).reset_index(drop=True)

    variables_destacadas = [
        "number_inpatient",
        "number_emergency",
        "number_outpatient"
    ]

    # Línea de referencia
    ax_readmision.axvline(
        tasa_general,
        color=NARANJA,
        linestyle="--",
        linewidth=1.8,
        zorder=1
    )

    # Dumbbell plot
    for i, fila in datos_readmision.iterrows():

        dentro = fila["Dentro de las cercas"]
        fuera = fila["Fuera de las cercas"]

        destacada = fila["Variable"] in variables_destacadas

        # Línea de conexión
        ax_readmision.plot(
            [dentro, fuera],
            [i, i],
            color=GRIS,
            linewidth=2.2,
            zorder=2
        )

        # Valores dentro de las cercas
        ax_readmision.scatter(
            dentro,
            i,
            s=75,
            color=GRIS,
            edgecolor=BLANCO,
            linewidth=0.8,
            zorder=3
        )

        # Valores fuera de las cercas
        # Mismo color para todas las variables
        ax_readmision.scatter(
            fuera,
            i,
            s=95 if destacada else 75,
            color=COLOR_PRINCIPAL,
            edgecolor=BLANCO,
            linewidth=0.8,
            zorder=4
        )

        # Etiquetas de las variables destacadas
        if destacada:

            ax_readmision.text(
                fuera + 0.65,
                i,
                f"{fuera:.2f}%",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=COLOR_PRINCIPAL
            )

    ax_readmision.set_yticks(
        np.arange(len(datos_readmision))
    )

    ax_readmision.set_yticklabels(
        datos_readmision["Variable"]
    )

    ax_readmision.set_ylim(
        -0.5,
        len(datos_readmision) - 0.5
    )

    ax_readmision.invert_yaxis()

    ax_readmision.set_xlim(0, 31)
    ax_readmision.set_xticks(np.arange(0, 31, 5))

    ax_readmision.xaxis.set_major_formatter(
        PercentFormatter(100, decimals=0)
    )

    ax_readmision.grid(
        axis="x",
        linestyle="--",
        alpha=0.18
    )

    limpiar_ejes(ax_readmision)

    # Destacar las tres variables de utilización previa
    for etiqueta in ax_readmision.get_yticklabels():

        if etiqueta.get_text() in variables_destacadas:

            etiqueta.set_fontweight("bold")
            etiqueta.set_color(COLOR_PRINCIPAL)

    titulo_seccion(
        ax_readmision,
        "Relación de los valores extremos con la readmisión temprana"
    )


    # ==========================================================
    # 5. LEYENDA DEL DUMBBELL PLOT
    # ==========================================================

    # Eje independiente para evitar superposiciones
    preparar_eje_informativo(ax_leyenda)

    elementos_leyenda = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=GRIS,
            markeredgecolor=GRIS,
            markersize=8,
            label="Dentro de las cercas"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_PRINCIPAL,
            markeredgecolor=COLOR_PRINCIPAL,
            markersize=8,
            label="Fuera de las cercas"
        ),
        Line2D(
            [0], [0],
            color=NARANJA,
            linestyle="--",
            linewidth=1.8,
            label=f"Tasa general ({tasa_general:.2f}%)"
        )
    ]

    ax_leyenda.legend(
        handles=elementos_leyenda,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=2.0,
        handletextpad=0.6
    )


    # ==========================================================
    # 6. PRINCIPAL HALLAZGO: NUMBER_INPATIENT
    # ==========================================================

    preparar_eje_informativo(ax_ratio)

    fila_inpatient = datos_readmision.loc[
        datos_readmision["Variable"] == "number_inpatient"
    ].iloc[0]

    ratio_inpatient = (
        fila_inpatient["Fuera de las cercas"]
        / fila_inpatient["Dentro de las cercas"]
    )

    # Recuadro independiente
    ax_ratio.add_patch(
        FancyBboxPatch(
            (0.01, 0.05),
            0.98,
            0.90,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor=COLOR_CLARO,
            edgecolor="none"
        )
    )

    ax_ratio.text(
        0.095,
        0.50,
        f"{ratio_inpatient:.1f}×",
        fontsize=28,
        fontweight="bold",
        color=COLOR_PRINCIPAL,
        ha="center",
        va="center"
    )

    ax_ratio.text(
        0.19,
        0.50,
        "Tasa de readmisión temprana fuera de las cercas de Tukey\n"
        "respecto de los valores dentro de ellas para number_inpatient.",
        fontsize=11,
        color=COLOR_TEXTO,
        va="center",
        linespacing=1.4
    )


    # ==========================================================
    # 7. EVALUACIÓN DE LA TRANSFORMACIÓN LOGARÍTMICA
    # ==========================================================

    datos_log = pd.DataFrame({
        "Variable": [
            "number_outpatient",
            "number_emergency",
            "number_inpatient"
        ],
        "Original": [
            61.98,
            78.59,
            37.76
        ],
        "log1p": [
            23.58,
            33.86,
            13.34
        ]
    })

    # Subdividir este bloque para reservar espacio
    # para el gráfico y su leyenda
    gs_log = gs[6].subgridspec(
        2, 1,
        height_ratios=[5, 1],
        hspace=0.30
    )

    ax_log.remove()

    ax_log = fig.add_subplot(gs_log[0])
    ax_log_leyenda = fig.add_subplot(gs_log[1])

    posiciones = np.arange(len(datos_log))
    alto_barra = 0.28

    barras_original = ax_log.barh(
        posiciones - alto_barra / 2,
        datos_log["Original"],
        height=alto_barra,
        color=GRIS,
        label="Distribución original"
    )

    barras_log = ax_log.barh(
        posiciones + alto_barra / 2,
        datos_log["log1p"],
        height=alto_barra,
        color=COLOR_PRINCIPAL,
        label="Distribución transformada"
    )

    ax_log.bar_label(
        barras_original,
        labels=[
            f"{valor:.2f}%"
            for valor in datos_log["Original"]
        ],
        padding=5,
        fontsize=10,
        color=COLOR_TEXTO
    )

    ax_log.bar_label(
        barras_log,
        labels=[
            f"{valor:.2f}%"
            for valor in datos_log["log1p"]
        ],
        padding=5,
        fontsize=10,
        fontweight="bold",
        color=COLOR_PRINCIPAL
    )

    ax_log.set_yticks(posiciones)

    ax_log.set_yticklabels(
        datos_log["Variable"]
    )

    ax_log.invert_yaxis()

    ax_log.set_xlim(0, 100)
    ax_log.set_xticks(np.arange(0, 101, 20))

    ax_log.xaxis.set_major_formatter(
        PercentFormatter(100, decimals=0)
    )

    ax_log.grid(
        axis="x",
        linestyle="--",
        alpha=0.18
    )

    limpiar_ejes(ax_log)

    titulo_seccion(
        ax_log,
        "Evaluación de la transformación logarítmica"
    )

    # Fórmula alineada con el título
    ax_log.set_title(
        r"$x'=\ln(1+x)$",
        loc="right",
        fontsize=15,
        color=COLOR_PRINCIPAL,
        pad=12
    )

    # Leyenda y descripción en un eje independiente
    preparar_eje_informativo(ax_log_leyenda)

    ax_log_leyenda.text(
        0.5,
        0.82,
        "Contribución del 1% superior a la variabilidad total",
        ha="center",
        va="center",
        fontsize=11,
        color=COLOR_TEXTO
    )

    ax_log_leyenda.legend(
        handles=[barras_original, barras_log],
        labels=[
            "Distribución original",
            "Distribución transformada"
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=2,
        frameon=False,
        fontsize=10
    )


    # ==========================================================
    # 8. EVALUACIÓN DE ESTRATEGIAS DE TRATAMIENTO
    # ==========================================================

    preparar_eje_informativo(ax_estrategias)

    titulo_seccion(
        ax_estrategias,
        "Evaluación de estrategias de tratamiento"
    )

    estrategias = [
        (
            "circle-x",
            "Eliminación",
            "No justificada: posible pérdida de información relevante.",
            ROJO
        ),
        (
            "circle-x",
            "Imputación",
            "Sin evidencia suficiente de errores de registro.",
            ROJO
        ),
        (
            "circle-exclamation-point",
            "Winsorización",
            "Posible pérdida de diferenciación entre valores elevados.",
            "#B18C36"
        ),
        (
            "chart-no-axes-combined",
            "Transformación logarítmica",
            "Alternativa evaluada para reducir la influencia de las colas.",
            COLOR_PRINCIPAL
        ),
        (
            "git-branch",
            "Segmentación",
            "Alternativa a explorar para representar niveles de utilización.",
            COLOR_PRINCIPAL
        )
    ]

    ALTO_RECUADRO = 0.17
    SEPARACION_RECUADROS = 0.025

    for i, (
        icono,
        estrategia,
        descripcion,
        color
    ) in enumerate(estrategias):

        y = (
            0.98
            - ALTO_RECUADRO
            - i * (ALTO_RECUADRO + SEPARACION_RECUADROS)
        )

        # Recuadro de fondo
        ax_estrategias.add_patch(
            FancyBboxPatch(
                (0.01, y),
                0.98,
                ALTO_RECUADRO,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor=COLOR_CLARO if i % 2 == 0 else BLANCO,
                edgecolor="none"
            )
        )

        # Ícono de menor tamaño
        agregar_icono(
            ax_estrategias,
            nombre=icono,
            x=0.045,
            y=y + ALTO_RECUADRO / 2,
            color=color,
            zoom=ZOOM_ICONOS_ESTRATEGIAS,
            grosor=1.8
        )

        # Nombre de la estrategia
        ax_estrategias.text(
            0.09,
            y + ALTO_RECUADRO * 0.70,
            estrategia,
            fontsize=12,
            fontweight="bold",
            color=color,
            va="center"
        )

        # Descripción
        ax_estrategias.text(
            0.09,
            y + ALTO_RECUADRO * 0.28,
            descripcion,
            fontsize=11,
            color=COLOR_TEXTO,
            va="center"
        )


    # ==========================================================
    # 9. CONCLUSIÓN GENERAL
    # ==========================================================

    preparar_eje_informativo(ax_conclusion)

    ax_conclusion.add_patch(
        FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.96,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor=COLOR_CLARO,
            edgecolor=COLOR_PRINCIPAL,
            linewidth=1
        )
    )

    agregar_icono(
        ax_conclusion,
        nombre="clipboard-check",
        x=0.045,
        y=0.50,
        color=COLOR_PRINCIPAL,
        zoom=ZOOM_ICONOS_CONCLUSION,
        grosor=1.8
    )

    ax_conclusion.text(
        0.09,
        0.76,
        "Conclusión general",
        fontsize=13,
        fontweight="bold",
        color=COLOR_PRINCIPAL,
        va="center"
    )

    ax_conclusion.text(
        0.09,
        0.34,
        "La entrega conserva los encuentros y usa cortes para los cuatro conteos.\n"
        "La transformación logarítmica se compara como alternativa.",
        fontsize=11,
        color=COLOR_TEXTO,
        va="center",
        linespacing=1.3
    )


    # ==========================================================
    # AJUSTES FINALES Y EXPORTACIÓN
    # ==========================================================

    fig.subplots_adjust(
        left=MARGEN_IZQUIERDO,
        right=MARGEN_DERECHO,
        top=0.935,
        bottom=0.025
    )
    return fig


def descargar_iconos():
    """Descarga los SVG faltantes de Lucide."""
    import requests
    carpeta = CARPETA / "iconos"
    carpeta.mkdir(exist_ok=True)
    iconos = ['database', 'hospital', 'target', 'flask-conical', 'filter-x', 'funnel-x', 'tag', 'git-branch', 'search', 'chart-no-axes-combined', 'alert-circle', 'check-circle', 'list-checks', 'network', 'layers', 'shield-check', 'list-filter', 'clipboard-check', 'x-circle', 'arrow-right-circle', 'circle-x', 'circle-exclamation-point', 'circle-alert']
    for nombre in iconos:
        destino = carpeta / f"{nombre}.svg"
        if not destino.exists():
            remoto = "circle-alert" if nombre == "circle-exclamation-point" else nombre
            respuesta = requests.get(f"https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/{remoto}.svg", timeout=20)
            respuesta.raise_for_status()
            destino.write_text(respuesta.text, encoding="utf-8")
