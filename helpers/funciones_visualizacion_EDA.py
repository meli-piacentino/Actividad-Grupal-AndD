import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import seaborn as sns
import numpy as np
import pandas as pd
import math
from IPython.display import display, Markdown

from .estilo_graficos import (
    AZUL, AZUL_CLARO, COLORES_READMISION, CORAL, CUADRICULA, GRIS, GRIS_CLARO,
    MAPA_CORRELACION, MAPA_MAGNITUD, PALETA, TINTA, TURQUESA, VIOLETA,
)

COLOR = AZUL
COLOR_OTROS = GRIS_CLARO
COLOR_MISSING = CORAL

# FUNCIONES PARA VARIABLES NUMERICAS
# Función para graficar
def plot_histograma(data, column, figsize=(6, 3), bins=15, kde=True, mvd=True, shade=True, snk=False):
    skewness = (data[column]).skew()
    kurtosis = (data[column]).kurt()
    media = (data[column]).mean()
    var = (data[column]).var()
    std = (data[column]).std()
    plt.figure(figsize=figsize)
    plt.grid(axis='y')
    sns.histplot(data[column], bins=bins, kde=kde, color=COLOR)
    if snk:
        plt.figtext(0.7, 0.8, f'Asimetría: {skewness:.2f}', fontsize=10, color=TINTA)
        plt.figtext(0.715, 0.73, f'Curtosis: {kurtosis:.2f}', fontsize=10, color=TINTA)
        plt.axvline(media, color=CORAL, linestyle='--', label='Media')
 

    # Sombreado
    if mvd and shade:
        plt.axvspan(media - std, media + std, alpha=0.16, color=AZUL_CLARO, label='±1 Std')
        plt.axvline(media + std, color=GRIS, linestyle=':', label='+1 Std')
        plt.axvline(media - std, color=GRIS, linestyle=':', label='-1 Std')
        plt.figtext(0.15, 0.80, f'Media: {media:.2f}', fontsize=10, color=TINTA)
        plt.figtext(0.15, 0.73, f'Var:   {var:.2f}',   fontsize=10, color=TINTA)
        plt.figtext(0.15, 0.66, f'Std:   {std:.2f}',   fontsize=10, color=TINTA)

    

    plt.title(f'Variable: {column}')
    plt.xlabel(f'{column}')
    plt.ylabel('Frecuencia')
    plt.show()
    
    return


def plot_distribution(
    df,
    column,
    bins=30,
    kde=True,
    discrete=False,
    show_mode=True,
    show_mean=True,
    show_median=True,
    type_stat = "count",
    show_std = True,
    title=None,
    xlabel=None,
    ax=None
):
    """
    Genera un histograma para visualizar la distribución de una variable numérica,
    con opciones para agregar KDE y señalar moda, media y mediana.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna que se desea analizar.
        bins: Cantidad de intervalos del histograma (por defecto: 30).
        kde: Si es True, agrega la curva KDE.
        discrete: Si es True, ajusta el histograma para variables discretas.
        show_mode: Si es True, calcula y marca la moda.
        show_mean: Si es True, calcula y marca la media.
        show_median: Si es True, calcula y marca la mediana.
        type_stat = "count" o "density",
        title: Título personalizado del gráfico (opcional).
        xlabel: Etiqueta personalizada del eje X (opcional).
        ax: Eje de Matplotlib donde se dibujará el gráfico (opcional).
    """

    # Obtener los datos y excluir valores faltantes
    values = df[column].dropna()

    # Crear figura solo si no se proporciona un eje
    show_figure = ax is None

    if show_figure:
        fig, ax = plt.subplots(figsize=(8, 5))

    # Histograma + KDE opcional
    histplot_kwargs = {
        "x": values,
        "kde": kde,
        "stat": type_stat,
        "ax": ax,
        "color": COLOR,
        "alpha": 0.7
    }

    if discrete:
        histplot_kwargs["discrete"] = True
    else:
        histplot_kwargs["bins"] = bins

    sns.histplot(**histplot_kwargs)

    # Calcular y marcar medidas estadísticas opcionales
    if show_mode and not values.empty:
        mode = values.mode().iloc[0]
        ax.axvline(
            mode, color=TURQUESA, linestyle="-.", linewidth=2,
            label=f"Moda: {mode:.2f}"
        )

    if show_mean and not values.empty:
        mean = values.mean()
        ax.axvline(
            mean, color=CORAL, linestyle="--", linewidth=2,
            label=f"Media: {mean:.2f}"
        )

    if show_median and not values.empty:
        median = values.median()
        ax.axvline(
            median, color=VIOLETA, linestyle="-", linewidth=2,
            label=f"Mediana: {median:.2f}"
        )


    # Desvío estándar: intervalo media ± 1 std
    if show_std and not values.empty:
        mean = values.mean()
        std = values.std()

        ax.axvline(
            mean - std, color=GRIS, linestyle=":", linewidth=2,
            label=f"Media - 1 std: {mean - std:.2f}"
        )
        ax.axvline(
            mean + std, color=GRIS, linestyle=":", linewidth=2,
            label=f"Media + 1 std: {mean + std:.2f}"
        )

    # Títulos y etiquetas
    if type_stat == 'count':
        string_ylabel = "Frecuencia"
    else:
        string_ylabel = "Density"
    ax.set_title(title if title else f"Distribución de {column}")
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel(string_ylabel)

    # Mostrar leyenda solo si hay medidas estadísticas
    if show_mode or show_mean or show_median:
        ax.legend()

    # Mostrar figura solo si la función la creó
    if show_figure:
        plt.tight_layout()
        plt.show()

    return ax


def plot_boxplot(
    df,
    column,
    orient="v",
    showfliers=True,
    show_details=False,
    title=None,
    xlabel=None,
    ylabel=None,
    color=AZUL_CLARO,
    ax=None
):
    """
    Genera un boxplot para visualizar la distribución de una variable numérica,
    con opciones para mostrar los cuartiles y los límites teóricos de outliers.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna que se desea analizar.
        orient: Orientación del boxplot ('v' vertical o 'h' horizontal).
        showfliers: Si es True, muestra los posibles outliers.
        show_details: Si es True, agrega líneas de referencia para Q1,
                      mediana, Q3 y límites teóricos de outliers.
        title: Título personalizado del gráfico (opcional).
        xlabel: Etiqueta personalizada del eje X (opcional).
        ylabel: Etiqueta personalizada del eje Y (opcional).
        color: Color del boxplot.
        ax: Eje de Matplotlib donde se dibujará el gráfico (opcional).
    """

    # Obtener los datos y excluir valores faltantes
    values = df[column].dropna()

    # Crear figura solo si no se proporciona un eje
    show_figure = ax is None

    if show_figure:
        fig, ax = plt.subplots(figsize=(6, 5))

    # Calcular cuartiles y rango intercuartílico
    Q1 = values.quantile(0.25)
    Q2 = values.median()
    Q3 = values.quantile(0.75)
    IQR = Q3 - Q1

    # Calcular límites teóricos para detectar outliers
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Crear boxplot
    if orient == "v":
        sns.boxplot(
            y=values,
            color=color,
            showfliers=showfliers,
            ax=ax
        )
    elif orient == "h":
        sns.boxplot(
            x=values,
            color=color,
            showfliers=showfliers,
            ax=ax
        )
    else:
        raise ValueError("orient debe ser 'v' o 'h'.")

    # Agregar líneas de referencia opcionales
    if show_details:

        reference_lines = [
            (Q1, AZUL, "Q1"),
            (Q2, VIOLETA, "Mediana"),
            (Q3, TURQUESA, "Q3"),
            (lower_limit, GRIS, "Límite inferior"),
            (upper_limit, CORAL, "Límite superior"),
        ]

        for value, line_color, label in reference_lines:

            if orient == "v":
                ax.axhline(
                    value,
                    color=line_color,
                    linestyle="--" if label in ["Q1", "Mediana", "Q3"] else ":",
                    linewidth=1,
                    label=f"{label}: {value:.2f}"
                )
            else:
                ax.axvline(
                    value,
                    color=line_color,
                    linestyle="--" if label in ["Q1", "Mediana", "Q3"] else ":",
                    linewidth=1,
                    label=f"{label}: {value:.2f}"
                )

        ax.legend(fontsize=8)

    # Títulos y etiquetas
    ax.set_title(title if title else f"Boxplot de {column}")

    if orient == "v":
        ax.set_xlabel(xlabel if xlabel else "")
        ax.set_ylabel(ylabel if ylabel else column)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    else:
        ax.set_xlabel(xlabel if xlabel else column)
        ax.set_ylabel(ylabel if ylabel else "")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Mostrar figura solo si la función la creó
    if show_figure:
        plt.tight_layout()
        plt.show()

    return ax





# FUNCIONES PARA VARIABLES CATEGORICAS

def plot_categorical_bar_distribution(
    df,
    column,
    type_stat="count",
    show_values=True,
    show_percentages=False,
    order=None,
    palette=None,
    title=None,
    xlabel=None,
    ylabel=None,
    ax=None
):
    """
    Genera un gráfico de barras para visualizar la distribución
    de frecuencias de una variable categórica.

    Permite representar frecuencias absolutas o relativas y
    mostrar cantidades y/o porcentajes como etiquetas.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna categórica.
        type_stat: Tipo de frecuencia representada en las barras:
                   "count" (absoluta) o "percent" (relativa).
        show_values: Si es True, muestra las frecuencias absolutas.
        show_percentages: Si es True, muestra los porcentajes.
        order: Orden personalizado de las categorías (opcional).
        palette: Paleta de colores del gráfico.
        title: Título personalizado (opcional).
        xlabel: Etiqueta del eje X (opcional).
        ylabel: Etiqueta del eje Y (opcional).
        ax: Eje de Matplotlib donde se dibujará el gráfico (opcional).
    """

    # Validar tipo de frecuencia
    if type_stat not in ("count", "percent"):
        raise ValueError("type_stat debe ser 'count' o 'percent'.")

    # Obtener los datos y excluir valores faltantes
    values = df[column].dropna()

    # Determinar el orden de las categorías
    if order is None:
        if isinstance(values.dtype, pd.CategoricalDtype) and values.dtype.ordered:
            order = values.cat.categories.tolist()
        else:
            order = values.value_counts().index.tolist()

    counts = values.value_counts().reindex(order, fill_value=0)

    # Calcular frecuencias relativas
    percentages = (
        counts / len(values) * 100
        if not values.empty
        else counts.astype(float)
    )

    # Seleccionar los valores que representarán las barras
    if type_stat == "count":
        plot_values = counts
        string_ylabel = "Cantidad"
    else:
        plot_values = percentages
        string_ylabel = "Frecuencia relativa (%)"

    # Crear figura solo si no se proporciona un eje
    show_figure = ax is None

    if show_figure:
        fig, ax = plt.subplots(figsize=(8, 5))

    if palette is None:
        colores = COLORES_READMISION if column == "readmitted" else {}
        palette = {categoria: colores.get(categoria, COLOR) for categoria in counts.index}

    sns.barplot(
        x=counts.index,
        y=plot_values.values,
        hue=counts.index,
        palette=palette,
        legend=False,
        errorbar=None,
        ax=ax
    )

    # Agregar etiquetas de valores y/o porcentajes
    if show_values or show_percentages:
        for i, (count, percentage, height) in enumerate(
            zip(counts, percentages, plot_values)
        ):
            label = []

            if show_values:
                label.append(f"{count}")

            if show_percentages:
                label.append(f"{percentage:.1f}%")

            ax.text(
                i,
                height,
                "\n".join(label),
                ha="center",
                va="bottom"
            )

    # Títulos y etiquetas
    ax.set_title(title if title else f"Distribución de {column}")
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel(ylabel if ylabel else string_ylabel)

    # Mostrar figura solo si la función la creó
    if show_figure:
        plt.tight_layout()
        plt.show()

    return ax

def plot_categorical_pie(
    df,
    column,
    show_values=False,
    show_percentages=True,
    palette=None,
    startangle=90,
    title=None,
    order=None,
    ax=None,
    donut=False,
    donut_width=0.35,
    show_legend=False,
    legend_ncol=2,
    highlight_category=None,
    highlight_label=None
):
    """
    Genera un gráfico de torta o de dona para visualizar
    la proporción de cada categoría de una variable.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna categórica.
        show_values: Si es True, muestra las frecuencias absolutas.
        show_percentages: Si es True, muestra los porcentajes.
        palette: Paleta de colores o diccionario categoría-color.
        startangle: Ángulo inicial del gráfico.
        title: Título personalizado (opcional).
        order: Orden personalizado de las categorías (opcional).
        ax: Eje de Matplotlib donde se dibujará el gráfico (opcional).
        donut: Si es True, genera un gráfico de dona.
        donut_width: Grosor del anillo del gráfico de dona.
        show_legend: Si es True, muestra las etiquetas y
            frecuencias en una leyenda externa.
        legend_ncol: Cantidad de columnas de la leyenda.
        highlight_category: Categoría cuyo porcentaje se
            destaca en el centro del gráfico de dona.
        highlight_label: Texto personalizado para la
            categoría destacada.
    """

    values = df[column].dropna()

    # Determinar el orden de las categorías
    if order is None:
        if isinstance(values.dtype, pd.CategoricalDtype) and values.dtype.ordered:
            order = values.cat.categories.tolist()
        else:
            order = values.value_counts().index.tolist()

    counts = values.value_counts().reindex(order, fill_value=0)
    counts = counts[counts > 0]

    # Calcular frecuencias relativas
    percentages = counts / counts.sum() * 100

    # Asignar colores
    if isinstance(palette, dict):
        colors = [
            palette.get(categoria, GRIS)
            for categoria in counts.index
        ]

    elif palette is None and column == "readmitted":
        colors = [
            COLORES_READMISION.get(categoria, GRIS)
            for categoria in counts.index
        ]

    else:
        colors = sns.color_palette(
            PALETA if palette is None else palette,
            n_colors=len(counts)
        )

    # Formato de las etiquetas internas
    def format_label(pct):
        label = []

        if show_percentages:
            label.append(f"{pct:.1f}%")

        if show_values:
            count = int(round(pct / 100 * counts.sum()))
            label.append(f"{count}")

        return "\n".join(label)

    # Crear figura solo si no se proporciona un eje
    show_figure = ax is None

    if show_figure:
        fig, ax = plt.subplots(figsize=(7, 7))

    # Configuración del gráfico
    pie_kwargs = {
        "labels": None if show_legend else counts.index,
        "colors": colors,
        "startangle": startangle,
        "autopct": (
            format_label
            if not show_legend and (show_values or show_percentages)
            else None
        )
    }

    # Configuración del gráfico de dona
    if donut:
        pie_kwargs["wedgeprops"] = {
            "width": donut_width,
            "edgecolor": "white",
            "linewidth": 1.5
        }
        pie_kwargs["pctdistance"] = 1 - donut_width / 2

    # Generar gráfico
    pie_result = ax.pie(counts, **pie_kwargs)
    wedges = pie_result[0]

    # Leyenda externa
    if show_legend:

        legend_labels = []

        for category, count in counts.items():

            label = str(category)
            details = []

            if show_values:
                details.append(f"{count}")

            if show_percentages:
                details.append(f"{percentages[category]:.1f}%")

            if details:
                label += f" ({', '.join(details)})"

            legend_labels.append(label)

        ax.legend(
            wedges,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=legend_ncol,
            frameon=False,
            fontsize=10
        )

    # Destacar una categoría en el centro de la dona
    if donut and highlight_category in percentages.index:

        ax.text(
            0, 0.08,
            f"{percentages[highlight_category]:.1f}%",
            ha="center",
            va="center",
            fontsize=24,
            fontweight="bold"
        )

        ax.text(
            0, -0.13,
            highlight_label if highlight_label is not None
            else str(highlight_category),
            ha="center",
            va="center",
            fontsize=11
        )

    # Configuración del título y los ejes
    ax.set_title(
        title if title else f"Distribución de {column}"
    )

    ax.axis("equal")

    # Mostrar figura solo si la función la creó
    if show_figure:
        plt.tight_layout()
        plt.show()

    return ax


def plot_distributions(df, columns=None, n_cols=2, sample_size=1000, figsize=None):
    """
    Visualiza la distribución de variables numéricas.

    Incluye:
    - Boxplot superior
    - Histograma de frecuencias inferior
    - Media, mediana y moda
    - Outliers identificados mediante IQR
    - Valores originales, sin transformaciones

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame que contiene los datos.
    columns : list, opcional
        Variables a analizar. Si es None, selecciona las numéricas.
    n_cols : int
        Cantidad de columnas de gráficos.
    sample_size : int
        Máximo de puntos normales y outliers a mostrar por separado.
    figsize : tuple, opcional
        Tamaño de la figura.

    Retorna
    -------
    fig : matplotlib.figure.Figure
    """

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    if not columns:
        raise ValueError("No hay variables numéricas para graficar.")

    # Paleta
    colors = {
        "box": AZUL_CLARO,
        "hist": AZUL,
        "normal": AZUL_CLARO,
        "outlier": CORAL,
        "media": CORAL,
        "mediana": VIOLETA,
        "moda": TURQUESA,
    }

    n_rows = math.ceil(len(columns) / n_cols)

    if figsize is None:
        figsize = (8.5 * n_cols, 5.2 * n_rows + 1.3)

    fig = plt.figure(figsize=figsize)
    alto = figsize[1]

    outer = fig.add_gridspec(
        n_rows,
        n_cols,
        hspace=0.55,
        wspace=0.22,
        left=0.06,
        right=0.97,
        # Reserva un espacio fijo (en pulgadas) para el título general.
        top=1 - 1.5 / alto,
        bottom=0.55 / alto
    )

    rng = np.random.default_rng(42)

    for i, variable in enumerate(columns):

        row, col = divmod(i, n_cols)

        inner = outer[row, col].subgridspec(
            2, 1,
            height_ratios=[0.85, 2],
            hspace=0.08
        )

        ax_hist = fig.add_subplot(inner[1])
        ax_box = fig.add_subplot(inner[0], sharex=ax_hist)

        # Obtener los valores válidos y garantizar compatibilidad con NumPy
        s = df[variable].dropna().astype("float64")

        if s.empty:
            ax_box.set_visible(False)
            ax_hist.set_visible(False)
            continue

        # =====================================
        # ESTADÍSTICAS
        # =====================================

        media = s.mean()
        mediana = s.median()
        moda = s.mode().iloc[0]
        asimetria = s.skew()
        curtosis_exceso = s.kurt()

        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (s < lower) | (s > upper)

        normales = s[~mask]
        outliers = s[mask]

        # =====================================
        # BOXPLOT SUPERIOR
        # =====================================

        ax_box.boxplot(
            s,
            vert=False,
            positions=[0.72],
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            boxprops={
                "facecolor": colors["box"],
                "edgecolor": "#57528A",
                "linewidth": 1.3
            },
            medianprops={
                "color": "#312E81",
                "linewidth": 2.3
            },
            whiskerprops={
                "color": "#57528A",
                "linewidth": 1.3
            },
            capprops={
                "color": "#57528A",
                "linewidth": 1.3
            }
        )

        # Observaciones normales
        normales_sample = normales.sample(
            n=min(len(normales), sample_size),
            random_state=42
        )

        ax_box.scatter(
            normales_sample,
            0.25 + rng.uniform(-0.07, 0.07, len(normales_sample)),
            s=10,
            color=colors["normal"],
            alpha=0.4,
            edgecolors="none"
        )

        # Outliers
        outliers_sample = outliers.sample(
            n=min(len(outliers), sample_size),
            random_state=42
        )

        ax_box.scatter(
            outliers_sample,
            0.25 + rng.uniform(-0.08, 0.08, len(outliers_sample)),
            s=11,
            color=colors["outlier"],
            alpha=0.5,
            edgecolors="none"
        )

        ax_box.set_ylim(0.05, 1.05)
        ax_box.set_yticks([])
        ax_box.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_box.grid(False)

        sns.despine(ax=ax_box, left=True, bottom=True)

        # =====================================
        # HISTOGRAMA INFERIOR
        # =====================================

        # Bins enteros para variables de conteo
        es_conteo = bool(np.all(np.isclose(s, np.round(s))))
        if es_conteo:
            bins = np.arange(
                np.floor(s.min()) - 0.5,
                np.ceil(s.max()) + 1.5,
                1
            )
        else:
            bins = "auto"

        sns.histplot(
            s,
            bins=bins,
            ax=ax_hist,
            color=colors["hist"],
            edgecolor="white",
            linewidth=0.4,
            alpha=0.85
        )

        # Margen superior para que la leyenda no tape las barras.
        ax_hist.set_ylim(0, ax_hist.get_ylim()[1] * 1.3)
        if es_conteo:
            ax_hist.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Medidas de tendencia central
        stats = [
            ("Media", media, colors["media"], "--"),
            ("Mediana", mediana, colors["mediana"], "-."),
            ("Moda", moda, colors["moda"], ":")
        ]

        handles = []

        for name, value, color, linestyle in stats:

            ax_hist.axvline(
                value,
                color=color,
                linestyle=linestyle,
                linewidth=2,
                zorder=5
            )

            handles.append(
                Line2D(
                    [0], [0],
                    color=color,
                    linestyle=linestyle,
                    lw=2,
                    label=f"{name}: {value:.2f}"
                )
            )

        ax_hist.legend(
            handles=handles,
            loc="upper right",
            fontsize=9,
            frameon=True,
            facecolor="white",
            edgecolor=CUADRICULA,
            framealpha=0.95
        )

        # =====================================
        # FORMATO
        # =====================================

        n_outliers = len(outliers)
        pct = 100 * n_outliers / len(s)

        ax_box.set_title(
            variable.replace("_", " ").title(),
            fontsize=13,
            fontweight="bold",
            loc="left",
            pad=24
        )

        ax_box.text(
            1, 1.12,
            f"Outliers: {n_outliers:,} ({pct:.1f} %)",
            transform=ax_box.transAxes,
            ha="right",
            fontsize=9,
            color=colors["outlier"]
        )
        ax_box.text(
            0, 1.12,
            f"Asimetría: {asimetria:.2f} · Curtosis (exceso): {curtosis_exceso:.2f}",
            transform=ax_box.transAxes,
            ha="left",
            fontsize=9,
            color=GRIS
        )

        ax_hist.set_xlabel("Valor", fontsize=10)
        ax_hist.set_ylabel("Frecuencia", fontsize=10)

        ax_hist.grid(axis="y", alpha=0.2)
        ax_hist.grid(axis="x", visible=False)
        ax_hist.set_axisbelow(True)

        sns.despine(ax=ax_hist)

    fig.suptitle(
        "Distribución de variables numéricas",
        fontsize=20,
        fontweight="bold",
        y=1 - 0.3 / alto
    )
    plt.show()



def plot_categorical_distributions(
    df,
    columns,
    n_cols=2,
    top_n=8,
    max_plots_per_figure=8,
    title="Distribución de variables categóricas"
):
    """
    Visualiza distribuciones categóricas.

    - Divide las variables en varias figuras.
    - Utiliza porcentajes.
    - Mantiene una escala común de 0 a 100 %.
    - Agrupa categorías poco frecuentes en 'Otros'.
    - Identifica valores faltantes, incluyendo '?'.
    """

    if not columns:
        raise ValueError("No se especificaron variables categóricas.")

    columnas_variables = [
        column for column in columns
        if df[column].dropna().nunique() > 1
    ]
    omitidas = [column for column in columns if column not in columnas_variables]
    if omitidas:
        print(
            "Se omiten variables con un único valor observado (100%): "
            + ", ".join(omitidas)
        )
    if not columnas_variables:
        return []

    figures = []

    for start in range(0, len(columnas_variables), max_plots_per_figure):

        subset = columnas_variables[start:start + max_plots_per_figure]
        n_rows = math.ceil(len(subset) / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(16, n_rows * 3.8),
            constrained_layout=True,
            squeeze=False
        )

        axes = axes.flatten()

        for i, column in enumerate(subset):

            ax = axes[i]

            # Identificar si la variable es ordinal
            is_ordinal = (
                isinstance(df[column].dtype, pd.CategoricalDtype) and df[column].cat.ordered)

            # Conservar el orden original de las categorías ordinales
            if is_ordinal:
                category_order = df[column].cat.categories.tolist()

            # Preparar los valores
            values = (
                df[column]
                .astype("string")
                .str.strip()
                .replace({"?": pd.NA, "": pd.NA})
                .fillna("Sin datos")
                )

            counts = values.value_counts()
            n_unique = counts.size

            # Separar valores faltantes
            missing = counts.get("Sin datos", 0)
            counts = counts.drop("Sin datos", errors="ignore")
            if is_ordinal:
                # Respetar el orden natural de las categorías
                top = counts.reindex(category_order, fill_value=0)
            else:
                # Seleccionar las categorías más frecuentes
                top = counts.head(top_n).copy()
            
            if len(counts) > top_n:
                top.loc["Otros"] = counts.iloc[top_n:].sum()

            # Incorporar los valores faltantes
            if missing > 0:
                top.loc["Sin datos"] = missing

            # Calcular frecuencias relativas
            percentages = top / len(values) * 100

            # Ordenar por frecuencia únicamente las variables nominales
            if not is_ordinal:
                percentages = percentages.sort_values(ascending=False)

            colors = [
                COLOR_MISSING if cat == "Sin datos"
                else COLOR_OTROS if cat == "Otros"
                else COLOR
                for cat in percentages.index
            ]

            bars = ax.barh(
                percentages.index,
                percentages.values,
                color=colors,
                height=0.65
            )

            ax.invert_yaxis()

            # Etiquetas de porcentaje
            for bar, (cat, pct) in zip(bars, percentages.items()):

                inside = pct >= 85

                ax.text(
                    pct - 1.5 if inside else pct + 1.5,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%",
                    va="center",
                    ha="right" if inside else "left",
                    fontsize=9,
                    color="white" if inside and cat != "Otros" else TINTA
                )

            ax.set_title(
                column.replace("_", " ").title(),
                loc="left",
                fontsize=12,
                fontweight="bold",
                pad=17
            )

            ax.text(
                1, 1.04,
                f"{n_unique} categorías",
                transform=ax.transAxes,
                ha="right",
                fontsize=9,
                color="gray"
            )

            ax.set_xlim(0, 110)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

            ax.grid(axis="x", alpha=0.15)
            ax.set_axisbelow(True)

            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)

        for ax in axes[len(subset):]:
            ax.remove()

        fig.suptitle(
            title,
            fontsize=17,
            fontweight="bold"
        )

        plt.show()
        figures.append(fig)

    return figures

def plot_resumen_faltantes(resumen, top_n=20, solo_faltantes=True):
    """Barras horizontales de porcentajes de faltantes."""
    datos = resumen.copy()
    if solo_faltantes:
        datos = datos[datos['Faltantes (%)'] > 0]
    datos = datos.nlargest(top_n, 'Faltantes (%)').sort_values('Faltantes (%)')
    if datos.empty:
        print('No hay variables con faltantes en la selección.')
        return None
    fig, ax = plt.subplots(figsize=(10, max(3, len(datos) * 0.38)))

    ax.barh(
        datos["Variable"],
        datos["Faltantes (%)"],
        color=COLOR_MISSING
    )
    for y, pct in enumerate(datos['Faltantes (%)']):
        ax.text(min(pct + 1, 100), y, f'{pct:.1f}%', va='center', fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel('Faltantes (%)')
    ax.set_title('Proporción de datos faltantes')
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def plot_faltantes_por_grupo_bis(tabla, variable='', grupo='', top_n=20):
    """Muestra cómo cambia la tasa de faltantes según un grupo observado."""
    datos = tabla.nlargest(top_n, 'Faltantes (%)').sort_values('Faltantes (%)')
    if datos.empty:
        print('No hay grupos que cumplan el mínimo de registros.')
        return None
    fig, ax = plt.subplots(figsize=(10, max(3, 0.42 * len(datos))))
    ax.barh(datos['Grupo'], datos['Faltantes (%)'], color=COLOR)
    for y, (_, row) in enumerate(datos.iterrows()):
        ax.text(min(row['Faltantes (%)'] + 1, 100), y,
                f"{row['Faltantes (%)']:.1f}% (n={int(row['Registros']):,})",
                va='center', fontsize=9)
    ax.set_xlim(0, 120)
    ax.set_xlabel('Faltantes (%)')
    ax.set_title(f"Ausencia de {variable} según {grupo}".strip())
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


from IPython.display import display, Markdown

def plot_faltantes_por_grupo(tabla, variable='', grupo='', top_n=20):
    """Muestra la tabla y el gráfico de faltantes según un grupo observado."""

    # Título general
    display(Markdown(f"### Ausencia de `{variable}` según `{grupo}`"))

    # Selección de los grupos
    datos = tabla.nlargest(top_n, 'Faltantes (%)')

    if datos.empty:
        print('No hay grupos que cumplan el mínimo de registros.')
        return None

    # Mostrar tabla
    display(datos.reset_index(drop=True))

    # Ordenar los datos para el gráfico
    datos = datos.sort_values('Faltantes (%)')

    # Generar gráfico
    fig, ax = plt.subplots(figsize=(10, max(3, 0.42 * len(datos))))

    ax.barh(datos['Grupo'], datos['Faltantes (%)'], color=COLOR)

    for y, (_, row) in enumerate(datos.iterrows()):
        ax.text(
            min(row['Faltantes (%)'] + 1, 100), y,
            f"{row['Faltantes (%)']:.1f}% (n={int(row['Registros']):,})",
            va='center', fontsize=9
        )

    ax.set_xlim(0, 120)
    ax.set_xlabel('Faltantes (%)')
    ax.set_title(f"Ausencia de {variable} según {grupo}")
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)

    sns.despine(ax=ax, left=True)

    fig.tight_layout()
    plt.show()

    return fig


def plot_matriz_asociaciones(matriz, metodo='spearman', annot=None, figsize=None, vmax=1):
    """Mapa de calor para correlaciones y asociaciones entre variables.

    Spearman, Kendall y phi usan escala -1..1; V de Cramér y Eta² usan 0..1.
    """
    if matriz.empty:
        print('La matriz está vacía.')
        return None
    metodo = metodo.lower()
    metodos_validos = {
        'spearman', 'kendall', 'cramers', 'eta',
        'faltantes', 'phi', 'point_biserial'
    }
    if metodo not in metodos_validos:
        raise ValueError(
            "metodo debe ser 'spearman', 'kendall', 'cramers', 'eta', "
            "'faltantes', 'phi' o 'point_biserial'"
        )
    titulos = {'spearman': 'Correlaciones de Spearman',
               'kendall': 'Correlaciones tau-b de Kendall',
               'cramers': 'Asociación categórica: V de Cramér',
               'eta': 'Asociación categórica-numérica: η²',
               'faltantes': 'Coincidencia de faltantes: coeficiente phi',
               'phi': 'Correlaciones entre binarias: coeficiente phi',
               'point_biserial': 'Correlación punto-biserial'}
    n_f, n_c = matriz.shape
    if figsize is None:
        figsize = (max(7, n_c * .78 + 2), max(5, n_f * .40 + 2))
    if annot is None:
        annot = n_f <= 14 and n_c <= 14
    signed = metodo in {
        'spearman', 'kendall', 'faltantes', 'phi', 'point_biserial'
    }
    mask = matriz.isna().to_numpy()
    if n_f == n_c and list(matriz.index) == list(matriz.columns):
        mask = mask | np.triu(np.ones_like(mask, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
    matriz, mask=mask, ax=ax,
    cmap=MAPA_CORRELACION if signed else MAPA_MAGNITUD,
    vmin=-vmax if signed else 0,
    vmax=vmax,
    center=0 if signed else None,
    annot=annot, fmt='.2f', linewidths=.3,
    cbar_kws={'label': 'Correlación' if signed else 'Asociación'})
    ax.set_title(titulos[metodo], fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', labelrotation=50, labelsize=9)
    ax.tick_params(axis='y', labelsize=9)
    fig.tight_layout()
    return fig



def plot_asociaciones_objetivo(
    asociaciones,
    medida,
    top_n=15,
    objetivo="readmisión temprana (<30 días)"
):
    """
    Grafica las variables con mayor asociación con el objetivo
    para una determinada medida.

    Ordena las variables según la magnitud del coeficiente,
    conservando su signo cuando corresponde.
    """

    datos = asociaciones.loc[
        asociaciones["Medida"] == medida
    ].dropna(subset=["Asociación"]).copy()

    if datos.empty:
        print(f"No hay asociaciones disponibles para {medida}.")
        return

    # Ordenar por magnitud de la asociación
    datos["Magnitud"] = datos["Asociación"].abs()

    datos = (
        datos.sort_values("Magnitud", ascending=False)
        .head(top_n)
        .sort_values("Magnitud")
    )

    colores_tipo = {
        "Numérica": "#157D80",
        "Nominal": "#157D80",
        "Ordinal": "#E4AF56",
        "Binaria": "#157D80"
    }

    colores = datos["Tipo"].map(colores_tipo)

    fig, ax = plt.subplots(
        figsize=(10, max(3, len(datos) * 0.45 + 1.5))
    )

    barras = ax.barh(
        datos["Variable"],
        datos["Asociación"],
        color=colores
    )

    # Etiquetas con los valores de los coeficientes
    ax.bar_label(
        barras,
        fmt="%.3f",
        padding=5,
        fontsize=10
    )

    # Ajustar los límites según el rango observado
    maximo = max(datos["Magnitud"].max() * 1.25, 0.01)

    if medida in ["Punto-biserial", "Phi"]:
        ax.set_xlim(-maximo, maximo)
        ax.axvline(0, color="gray", linewidth=0.8)
    else:
        ax.set_xlim(0, maximo)

    ax.set_xlabel(medida)
    ax.set_ylabel("Variable")

    ax.set_title(
        f"Asociaciones con {objetivo}\n{medida}"
    )

    # Diferenciar variables nominales y ordinales
    if datos["Tipo"].nunique() > 1:
        from matplotlib.patches import Patch

        leyenda = [
            Patch(color=colores_tipo[tipo], label=tipo)
            for tipo in datos["Tipo"].unique()
        ]

        ax.legend(handles=leyenda, title="Tipo de variable")

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.show()



def plot_asociaciones_objetivo_bis(resumen, medida='V de Cramér', top_n=15, objetivo='readmitted'):
    """Ranking de asociaciones con el objetivo, por medida estadística.

    Graficar V de Cramér y Eta² por separado: no son equivalentes.
    """
    datos = resumen[(resumen['Medida'] == medida) & resumen['Asociación'].notna()]
    datos = datos.nlargest(top_n, 'Asociación').sort_values('Asociación')
    if datos.empty:
        print(f'No hay resultados disponibles para {medida}.')
        return None
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.4 * len(datos))))
    ax.barh(datos['Variable'], datos['Asociación'], color=COLOR)
    for y, val in enumerate(datos['Asociación']):
        ax.text(val + .01, y, f'{val:.3f}', va='center', fontsize=9)
    ax.set_xlim(0, min(1.1, max(.1, datos['Asociación'].max() * 1.25)))
    ax.set_xlabel(medida)
    ax.set_title(f'Asociaciones con {objetivo} ({medida})', fontsize=13)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def plot_categorica_vs_objetivo(df, variable, objetivo='readmitted', top_n=12, min_registros=30):
    """Barras apiladas: distribución % del objetivo por categoría.

    Conserva las categorías del objetivo original (NO, >30, <30).
    Se muestran las categorías más frecuentes con >= min_registros.
    """
    datos = df[[variable, objetivo]].dropna().copy()
    frec = datos[variable].value_counts()
    categorias = frec[frec >= min_registros].head(top_n).index
    datos = datos[datos[variable].isin(categorias)]
    if datos.empty:
        print('No hay categorías suficientes para graficar.')
        return None
    tabla = 100 * pd.crosstab(datos[variable], datos[objetivo], normalize='index')
    tabla = tabla.reindex(categorias)
    fig, ax = plt.subplots(figsize=(11, max(4, .44 * len(tabla))))
    colores = [COLORES_READMISION.get(c, PALETA[i % len(PALETA)]) for i, c in enumerate(tabla)]
    tabla.plot(kind='barh', stacked=True, ax=ax, width=.75, color=colores)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Distribución de readmisión dentro de cada categoría (%)')
    ax.set_ylabel(variable)
    ax.set_title(f'{objetivo} según {variable}')
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(title=objetivo, bbox_to_anchor=(1.02, 1), loc='upper left')
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


def plot_numerica_vs_objetivo(df, numerica, objetivo='readmitted', showfliers=False):
    """Boxplot de una numérica por clases de readmisión; no elimina valores extremos."""
    datos = df[[numerica, objetivo]].dropna().copy()
    if datos.empty:
        print('No hay pares válidos para graficar.')
        return None
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=datos, x=objetivo, y=numerica, ax=ax,
                showfliers=showfliers, color=COLOR)
    ax.set_title(f'{numerica} según {objetivo}')
    ax.set_ylabel(numerica)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_tabla_faltantes_por_grupo(tabla, grupo, titulo=None):
    """Visualiza las tasas de ausencia mediante una tabla con escala de color."""

    columnas_info = [
        col for col in ["Grupo", "Descripción", "Registros"]
        if col in tabla.columns
    ]

    columnas_porcentajes = [
        col for col in tabla.columns
        if col not in columnas_info
    ]

    formatos = {
        col: "{:.2f} %"
        for col in columnas_porcentajes
    }

    formatos["Registros"] = "{:,.0f}"

    display(
        tabla.style
        .hide(axis="index")
        .format(formatos, na_rep="—")
        .background_gradient(
            cmap="GnBu",
            subset=columnas_porcentajes,
            vmin=0,
            vmax=100,
            axis=None
        )
        .set_caption(titulo if titulo is not None else f"Porcentaje de faltantes según {grupo}")
        .set_properties(**{
            "padding": "8px",
            "text-align": "center"
        })
        .set_table_styles([
            {
                "selector": "caption",
                "props": [
                    ("font-size", "16px"),
                    ("font-weight", "bold"),
                    ("text-align", "left"),
                    ("padding", "12px")
                ]
            }
        ])
    )
