import matplotlib.pyplot as plt
import seaborn as sns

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
    sns.histplot(data[column], bins=bins, kde=kde)
    if snk:
        plt.figtext(0.7, 0.8, f'Asimetría: {skewness:.2f}', fontsize=10, color='blue')
        plt.figtext(0.715, 0.73, f'Curtosis: {kurtosis:.2f}', fontsize=10, color='blue')
        plt.axvline(media, color='red', linestyle='--', label='Media')
 

    # Sombreado
    if mvd and shade:
        plt.axvspan(media - std, media + std, alpha=0.1, color='orange', label='±1 Std')
        plt.axvline(media + std, color='orange', linestyle=':', label='+1 Std')
        plt.axvline(media - std, color='orange', linestyle=':', label='-1 Std')
        plt.figtext(0.15, 0.80, f'Media: {media:.2f}', fontsize=10, color='red')
        plt.figtext(0.15, 0.73, f'Var:   {var:.2f}',   fontsize=10, color='red')
        plt.figtext(0.15, 0.66, f'Std:   {std:.2f}',   fontsize=10, color='orange')

    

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
    show_mode=True,
    show_mean=True,
    show_median=True,
    title=None,
    xlabel=None):

    """
    Genera un histograma para visualizar la distribución de una variable numérica,
    con opciones para agregar KDE y señalar moda, media y mediana.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna que se desea analizar.
        bins: Cantidad de intervalos del histograma (por defecto: 30).
        kde: Si es True, agrega la curva KDE.
        show_mode: Si es True, calcula y marca la moda.
        show_mean: Si es True, calcula y marca la media.
        show_median: Si es True, calcula y marca la mediana.
        title: Título personalizado del gráfico (opcional).
        xlabel: Etiqueta personalizada del eje X (opcional).
    """

    # Obtener los datos y excluir valores faltantes
    values = df[column].dropna()

    # Crear figura
    fig, ax = plt.subplots(figsize=(8, 5))

    # Histograma + KDE opcional
    sns.histplot(
        values,
        bins=bins,
        kde=kde,
        stat='count',
        ax=ax,
        color='salmon',
        alpha=0.7
    )

    # Calcular y marcar medidas estadísticas opcionales
    if show_mode:
        mode = values.mode().iloc[0]
        ax.axvline(mode, color='yellow', linestyle='--', linewidth=2,
                   label=f'Moda: {mode:.2f}')

    if show_mean:
        mean = values.mean()
        ax.axvline(mean, color='red', linestyle='--', linewidth=2,
                   label=f'Media: {mean:.2f}')

    if show_median:
        median = values.median()
        ax.axvline(median, color='green', linestyle='--', linewidth=2,
                   label=f'Mediana: {median:.2f}')

    # Títulos y etiquetas
    ax.set_title(title if title else f'Distribución de {column}')
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel('Frecuencia')

    # Mostrar leyenda solo si hay medidas estadísticas
    if show_mode or show_mean or show_median:
        ax.legend()

    plt.tight_layout()
    plt.show()




# FUNCIONES PARA VARIABLES CATEGORICAS

def plot_categorical_bar_distribution(
    df,
    column,
    show_values=True,
    show_percentages=False,
    order=None,
    palette='pastel',
    title=None,
    xlabel=None,
    ylabel='Cantidad'):
    """
    Genera un gráfico de barras con la distribución de frecuencias
    de una variable categórica.

    Permite mostrar cantidades absolutas y/o porcentajes.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna categórica.
        show_values: Si es True, muestra las frecuencias absolutas.
        show_percentages: Si es True, muestra los porcentajes.
        order: Orden personalizado de las categorías (opcional).
        palette: Paleta de colores del gráfico.
        title: Título personalizado (opcional).
        xlabel: Etiqueta del eje X (opcional).
        ylabel: Etiqueta del eje Y (opcional).
    """

    values = df[column].dropna()

    if order is None:
        order = values.value_counts().index.tolist()

    counts = values.value_counts().reindex(order, fill_value=0)
    percentages = counts / len(values) * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.countplot(
        x=column,
        data=df,
        order=order,
        hue=column,
        palette=palette,
        legend=False,
        ax=ax
    )

    if show_values or show_percentages:
        for i, count in enumerate(counts):
            label = []

            if show_values:
                label.append(f'{count}')

            if show_percentages:
                label.append(f'{percentages.iloc[i]:.1f}%')

            ax.text(
                i,
                count,
                '\n'.join(label),
                ha='center',
                va='bottom'
            )

    ax.set_title(title if title else f'Distribución de {column}')
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel(ylabel)

    plt.tight_layout()
    plt.show()

def plot_categorical_pie(
    df,
    column,
    show_values=False,
    show_percentages=True,
    palette='pastel',
    startangle=90,
    title=None):
    """
    Genera un gráfico de torta para visualizar la proporción
    de cada categoría de una variable.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna categórica.
        show_values: Si es True, muestra las frecuencias absolutas.
        show_percentages: Si es True, muestra los porcentajes.
        palette: Paleta de colores del gráfico.
        startangle: Ángulo inicial del gráfico.
        title: Título personalizado (opcional).
    """

    counts = df[column].dropna().value_counts()

    colors = sns.color_palette(palette, n_colors=len(counts))

    def format_label(pct):
        label = []

        if show_percentages:
            label.append(f'{pct:.1f}%')

        if show_values:
            count = int(round(pct / 100 * counts.sum()))
            label.append(f'{count}')

        return '\n'.join(label)

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.pie(
        counts,
        labels=counts.index,
        colors=colors,
        autopct=format_label if (show_values or show_percentages) else None,
        startangle=startangle
    )

    ax.set_title(title if title else f'Distribución de {column}')

    plt.tight_layout()
    plt.show()

def plot_relative_frequencies(
    df,
    column,
    show_percentages=True,
    show_values=False,
    order=None,
    palette='pastel',
    title=None,
    xlabel=None):
    """
    Genera un gráfico de barras con las frecuencias relativas
    de una variable categórica.

    Parámetros:
        df: DataFrame que contiene los datos.
        column: Nombre de la columna categórica.
        show_percentages: Si es True, muestra los porcentajes.
        show_values: Si es True, muestra las frecuencias absolutas.
        order: Orden personalizado de las categorías (opcional).
        palette: Paleta de colores del gráfico.
        title: Título personalizado (opcional).
        xlabel: Etiqueta del eje X (opcional).
    """

    values = df[column].dropna()

    if order is None:
        order = values.value_counts().index.tolist()

    counts = values.value_counts().reindex(order, fill_value=0)
    percentages = counts / len(values) * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        x=counts.index,
        y=percentages.values,
        hue=counts.index,
        palette=palette,
        legend=False,
        ax=ax
    )

    if show_percentages or show_values:
        for i, (percentage, count) in enumerate(zip(percentages, counts)):
            label = []

            if show_percentages:
                label.append(f'{percentage:.1f}%')

            if show_values:
                label.append(f'{count}')

            ax.text(
                i,
                percentage,
                '\n'.join(label),
                ha='center',
                va='bottom'
            )

    ax.set_title(title if title else f'Frecuencias relativas de {column}')
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel('Frecuencia relativa (%)')

    plt.tight_layout()
    plt.show()