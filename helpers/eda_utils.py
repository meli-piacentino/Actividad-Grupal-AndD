
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import csv
from scipy.stats import chi2_contingency


# Códigos del diccionario dataset/IDS_mapping.csv que representan dato desconocido.
CODIGOS_ADMIN_SIN_DATO = {
    'admission_type_id': (5, 6, 8),
    'admission_source_id': (9, 15, 17, 20, 21),
    'discharge_disposition_id': (18, 25, 26),
}
VALORES_FALTANTES_CODIFICADOS = {
    **{columna: tuple(map(str, codigos)) for columna, codigos in CODIGOS_ADMIN_SIN_DATO.items()},
    'gender': ('Unknown/Invalid',),
}

def decode_categorical_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decodifica los valores categóricos almacenados como bytes
    y los convierte en cadenas de texto (str).

    Recibe un DataFrame y devuelve una copia con los valores
    categóricos decodificados.
    """

    df = df.copy()

    # Identificar columnas de tipo object
    categorical_columns = df.select_dtypes(include=["object"]).columns

    # Decodificar los valores almacenados como bytes
    for column in categorical_columns:
        df[column] = df[column].map(
            lambda value: value.decode("utf-8")
            if isinstance(value, bytes)
            else value
        )

    return df


def replace_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reemplaza la representación de valores faltantes '?'
    por NaN, el formato utilizado por pandas.

    Recibe un DataFrame y devuelve una copia con los valores
    faltantes normalizados.
    """

    df = df.copy()

    # Reemplazar '?' por NaN
    df.replace("?", np.nan, inplace=True)

    return df


def set_variable_types(
    df: pd.DataFrame,
    numeric_columns,
    ordinal_categories,
    nominal_categories
) -> pd.DataFrame:
    """
    Ajusta los tipos de datos del DataFrame según la naturaleza
    de las variables del dataset.

    Las variables numéricas discretas se convierten a Int64,
    las categóricas nominales a category y las categóricas
    ordinales a category con orden definido.
    """

    df = df.copy()

    # Ajustar variables numéricas discretas
    df[numeric_columns] = df[numeric_columns].astype("Int64")

    # Ajustar variables categóricas nominales
    df[nominal_categories] = df[nominal_categories].astype("category")

    # Ajustar variables categóricas ordinales
    for column, categories in ordinal_categories.items():

        # Verificar que no existan categorías inesperadas
        unexpected_values = (
            set(df[column].dropna().unique()) - set(categories)
        )

        if unexpected_values:
            raise ValueError(
                f"Valores inesperados en '{column}': {unexpected_values}"
            )

        dtype = pd.CategoricalDtype(
            categories=categories,
            ordered=True
        )

        df[column] = df[column].astype(dtype)

    return df


def classify_skewness(value):
    """
    Clasifica el nivel de asimetría según el valor de skewness.
    """

    if pd.isna(value):
        return np.nan
    elif abs(value) <= 0.5:
        return "Aproximadamente simétrica"
    elif abs(value) <= 1:
        return "Asimetría moderada"
    else:
        return "Asimetría alta"


def classify_kurtosis(value, tolerance=0.1):
    """
    Clasifica la curtosis en platicúrtica, mesocúrtica o leptocúrtica.
    """

    if pd.isna(value):
        return np.nan
    elif value < -tolerance:
        return "Platicúrtica"
    elif value > tolerance:
        return "Leptocúrtica"
    else:
        return "Aproximadamente Mesocúrtica"


def calculate_shannon_entropy(df, column):
    """
    Calcula la entropía de Shannon de una variable categórica.

    Retorna:
        Entropía de Shannon y entropía normalizada.
    """

    values = df[column].dropna()

    if values.empty:
        return np.nan, np.nan

    probabilities = values.value_counts(normalize=True)

    entropy = -np.sum(probabilities * np.log2(probabilities))

    n_categories = len(probabilities)

    if n_categories > 1:
        normalized_entropy = entropy / np.log2(n_categories)
    else:
        normalized_entropy = 0

    return entropy, normalized_entropy

def resumen_distribuciones(df, variables):
    datos = df[variables]

    resumen = pd.DataFrame(index=variables)

    resumen["Skewness"] = datos.skew()
    resumen["Tipo de asimetría"] = resumen["Skewness"].apply(classify_skewness)

    # pandas.kurt() returns Fisher's excess kurtosis (normal distribution = 0).
    resumen["Kurtosis"] = datos.kurt()
    resumen["Tipo de curtosis"] = resumen["Kurtosis"].apply(classify_kurtosis)

    q1 = datos.quantile(0.25)
    q3 = datos.quantile(0.75)
    resumen["ICR"] = q3 - q1
    resumen["Rango"] = datos.max() - datos.min()
    resumen["ICR (% rango)"] = (
        100 * resumen["ICR"] / resumen["Rango"].replace(0, np.nan)
    )

    resumen["Ceros (%)"] = (datos == 0).mean() * 100
    resumen["Varianza/Media"] = (
        datos.var() / datos.mean().replace(0, np.nan)
    )

    return resumen.round(3)


def resumen_valores_extremos(df, variables):
    """Describe colas y cercas de Tukey a partir de los valores finitos observados."""
    filas = []
    for variable in variables:
        valores = pd.to_numeric(df[variable], errors="coerce")
        valores = valores.loc[np.isfinite(valores)].dropna()
        q1, q3, p99 = valores.quantile([0.25, 0.75, 0.99])
        icr = q3 - q1
        inferior, superior = q1 - 1.5 * icr, q3 + 1.5 * icr
        fuera = valores.lt(inferior) | valores.gt(superior)
        filas.append({
            "Variable": variable, "Mínimo": valores.min(), "Q1": q1, "Q3": q3,
            "ICR": icr, "P99": p99, "Máximo": valores.max(),
            "Ceros (%)": 100 * valores.eq(0).mean(),
            "Cerca inferior": inferior, "Cerca superior": superior,
            "Fuera de cercas": int(fuera.sum()), "Fuera de cercas (%)": 100 * fuera.mean(),
        })
    return pd.DataFrame(filas).set_index("Variable")


def limpiar_faltantes_eda(df, columnas=None):
    """
    Devuelve una copia del DataFrame convirtiendo los signos
    de interrogación y las cadenas vacías o compuestas
    únicamente por espacios en valores faltantes (pd.NA).

    La limpieza se aplica sobre las columnas de tipo object,
    string o category.

    Conserva las categorías explícitas asociadas a información
    desconocida o no disponible, incluyendo el literal 'None'
    de los resultados de laboratorio (medición no disponible).

    Si pandas convirtió previamente el literal 'None' en NaN
    durante la importación, es necesario releer el CSV.
    """
    datos = df.copy()
    columnas = list(datos.columns) if columnas is None else list(columnas)
    for col in columnas:
        dtype = datos[col].dtype
        if pd.api.types.is_object_dtype(dtype) or isinstance(
            dtype, (pd.StringDtype, pd.CategoricalDtype)
        ):
            texto = datos[col].astype('string').str.strip()
            es_faltante = texto.isin(['?', ''])
            datos.loc[es_faltante, col] = pd.NA
    return datos


def texto_para_faltantes(valores):
    """Unifica códigos administrativos enteros y textos para compararlos con las reglas."""
    if valores.name in CODIGOS_ADMIN_SIN_DATO:
        valores = pd.to_numeric(valores, errors='coerce').astype('Int64')
    return valores.astype('string').str.strip()


def detectar_faltantes_codificados(df):
    """Devuelve una máscara por variable con marcadores del diccionario."""
    return pd.DataFrame({
        columna: texto_para_faltantes(df[columna]).isin(marcadores)
        for columna, marcadores in VALORES_FALTANTES_CODIFICADOS.items()
        if columna in df.columns
    }, index=df.index)


def resumen_faltantes(df, columnas=None):
    """Resume cantidades y porcentajes de NA por variable (df ya limpio)."""
    columnas = list(df.columns) if columnas is None else list(columnas)
    total = len(df)
    salida = pd.DataFrame({
        'Variable': columnas,
        'Faltantes': [df[c].isna().sum() for c in columnas],
        'Total': total,
    })
    salida['Faltantes (%)'] = (100 * salida['Faltantes'] / total) if total else np.nan
    return salida.sort_values('Faltantes (%)', ascending=False).reset_index(drop=True)


def faltantes_por_grupo(
    df, variable, grupo, min_registros=30, etiquetas=None
):
    """Porcentaje de ausencia en 'variable' por categoría observada de 'grupo'.

    Útil para explorar patrones MAR/MCAR, pero NO prueba un mecanismo MAR.
    """
    datos = pd.DataFrame({
        'Grupo': df[grupo].astype('string').fillna('Sin datos'),
        'Faltante': df[variable].isna(),
    })

    salida = (
        datos.groupby('Grupo', dropna=False)['Faltante']
        .agg(Registros='size', Faltantes='sum', Tasa='mean')
        .reset_index()
    )

    salida['Faltantes (%)'] = 100 * salida['Tasa']
    salida = salida.loc[salida['Registros'] >= min_registros]

    # Incorporar las descripciones de los códigos
    if etiquetas is not None:
        etiquetas = {
            str(codigo): descripcion
            for codigo, descripcion in etiquetas.items()
        }

        salida.insert(
            1,
            'Descripción',
            salida['Grupo'].map(etiquetas).fillna(salida['Grupo'])
        )

    return (
        salida.drop(columns='Tasa')
        .sort_values('Faltantes (%)', ascending=False)
        .reset_index(drop=True)
    )


def matriz_faltantes(df, columnas=None):
    """Correlaciones phi entre indicadores binarios de ausencia (1=NA).

    Variables sin variación de faltantes producen NaN y se omiten.
    """
    columnas = list(df.columns) if columnas is None else list(columnas)
    mask = df[columnas].isna().astype(int)
    mask = mask.loc[:, mask.nunique() > 1]
    return mask.corr()


def matriz_spearman(df, numericas, min_periodos=20):
    """
    Calcula la matriz de correlaciones de Spearman y la matriz
    de cantidad de pares de observaciones válidas.

    Parámetros:
        df: DataFrame que contiene los datos.
        numericas: Lista de variables numéricas a analizar.
        min_periodos: Cantidad mínima de pares de observaciones
            válidas requeridos para calcular cada coeficiente.

    Retorna:
        corr: DataFrame con los coeficientes de Spearman.
        n_pares: DataFrame con la cantidad de observaciones
            válidas compartidas por cada par de variables.

    Los valores faltantes se excluyen de manera independiente
    para cada par de variables.
    """
    datos = df[list(numericas)].apply(pd.to_numeric, errors='coerce')
    corr = datos.corr(method='spearman', min_periods=min_periodos)
    valido = datos.notna().astype('int64')
    n_pares = valido.T @ valido
    return corr, n_pares


def matriz_kendall_Bis(df, numericas, min_periodos=20):
    """Devuelve tau-b de Kendall y matriz N de pares completos."""
    datos = df[list(numericas)].apply(pd.to_numeric, errors='coerce')
    corr = datos.corr(method='kendall', min_periods=min_periodos)
    valido = datos.notna().astype('int64')
    n_pares = valido.T @ valido
    for columna in datos:
        if (
            datos[columna].nunique(dropna=True) > 1
            and n_pares.loc[columna, columna] >= min_periodos
        ):
            corr.loc[columna, columna] = 1.0
    return corr, n_pares

def matriz_kendall(df, numericas, min_periodos=20):
    """
    Devuelve la matriz de coeficientes de correlación de
    Kendall τ-b y la matriz de cantidad de pares de
    observaciones válidas.
    """
    datos = df[list(numericas)].apply(pd.to_numeric, errors='coerce')

    corr = datos.corr(method='kendall')

    valido = datos.notna().astype('int64')
    n_pares = valido.T @ valido

    # Excluir correlaciones con una cantidad insuficiente de pares válidos
    corr = corr.where(n_pares >= min_periodos)

    # Excluir correlaciones de variables constantes
    for columna in datos:
        if datos[columna].nunique(dropna=True) <= 1:
            corr.loc[columna, :] = np.nan
            corr.loc[:, columna] = np.nan

    return corr, n_pares

def verificar_pares_validos(n_pares, n_total):
    """
    Verifica la cantidad de observaciones válidas utilizadas
    para el cálculo de las asociaciones entre variables.

    Parámetros:
        n_pares: Matriz de cantidad de pares válidos.
        n_total: Cantidad total de observaciones del conjunto
            de datos analizado.

    Si todos los pares contienen la totalidad de las
    observaciones, informa el resultado. En caso contrario,
    muestra un resumen y la matriz de pares válidos.
    """

    if n_pares.eq(n_total).all().all():
        print(
            f"Todas las asociaciones se calculan utilizando "
            f"la totalidad de las observaciones (N = {n_total})."
        )

    else:
        print(
            "No todas las asociaciones se calculan utilizando "
            "la totalidad de las observaciones."
        )

        print(f"Total de observaciones: {n_total}")
        print(f"Mínimo de pares válidos: {n_pares.min().min()}")
        print(f"Máximo de pares válidos: {n_pares.max().max()}")

        display(n_pares)


def coeficiente_phi(serie_a, serie_b):
    """Coeficiente phi para dos variables binarias y N de pares completos.

    El signo depende del orden lexicográfico de las categorías; para reportes
    sin una codificación 0/1 con sentido definido, interpretar su magnitud.
    """
    pares = pd.DataFrame({'a': serie_a, 'b': serie_b}).dropna()
    n = len(pares)
    categorias_a = sorted(pares['a'].unique(), key=str)
    categorias_b = sorted(pares['b'].unique(), key=str)
    if n < 2 or len(categorias_a) != 2 or len(categorias_b) != 2:
        return np.nan, n

    tabla = pd.crosstab(
        pd.Categorical(pares['a'], categories=categorias_a),
        pd.Categorical(pares['b'], categories=categorias_b),
        dropna=False
    ).to_numpy()
    a, b = tabla[0]
    c, d = tabla[1]
    denominador = np.sqrt(
        tabla[0].sum() * tabla[1].sum()
        * tabla[:, 0].sum() * tabla[:, 1].sum()
    )
    return (float((a * d - b * c) / denominador), n) if denominador else (np.nan, n)


def correlacion_punto_biserial(binaria, numerica):
    """Correlación punto-biserial y N; el signo depende del orden binario."""
    pares = pd.DataFrame({
        'binaria': binaria,
        'numerica': pd.to_numeric(numerica, errors='coerce')
    }).dropna()
    n = len(pares)
    categorias = sorted(pares['binaria'].unique(), key=str)
    if n < 2 or len(categorias) != 2 or pares['numerica'].nunique() < 2:
        return np.nan, n
    codificada = pd.Categorical(
        pares['binaria'], categories=categorias, ordered=True
    ).codes
    valor = np.corrcoef(codificada, pares['numerica'])[0, 1]
    return (float(valor), n) if np.isfinite(valor) else (np.nan, n)


def matriz_phi(df, binarias, min_pares=30):
    """Matriz de coeficientes phi entre variables categóricas binarias."""
    columnas = list(binarias)
    matriz = pd.DataFrame(np.nan, index=columnas, columns=columnas, dtype=float)
    for i, a in enumerate(columnas):
        if df[a].nunique(dropna=True) != 2:
            continue
        matriz.loc[a, a] = 1.0
        for b in columnas[i + 1:]:
            valor, n = coeficiente_phi(df[a], df[b])
            if n >= min_pares:
                matriz.loc[a, b] = matriz.loc[b, a] = valor
    return matriz


def matriz_punto_biserial(df, binarias, numericas, min_pares=30):
    """Filas binarias, columnas numéricas: coeficientes punto-biseriales y N."""
    filas, columnas = list(binarias), list(numericas)
    matriz = pd.DataFrame(np.nan, index=filas, columns=columnas, dtype=float)
    n_pares = pd.DataFrame(0, index=filas, columns=columnas, dtype='int64')
    for binaria in filas:
        if df[binaria].nunique(dropna=True) != 2:
            continue
        for numerica in columnas:
            valor, n = correlacion_punto_biserial(df[binaria], df[numerica])
            n_pares.loc[binaria, numerica] = n
            if n >= min_pares:
                matriz.loc[binaria, numerica] = valor
    return matriz, n_pares


def cramers_v(serie_a, serie_b, corregido=True):
    """V de Cramér y N de pares válidos; NaN si no hay variación.

    Por defecto aplica corrección de sesgo (útil con muchas categorías).
    No debe aplicarse a códigos de identificación únicos por registro.
    """
    pares = pd.DataFrame({'a': serie_a, 'b': serie_b}).dropna()
    n = len(pares)
    if n < 2:
        return np.nan, n
    tabla = pd.crosstab(pares['a'], pares['b'])
    if min(tabla.shape) < 2:
        return np.nan, n
    try:
        chi2 = chi2_contingency(tabla, correction=False)[0]
    except ValueError:
        return np.nan, n
    return cramers_v_desde_chi2(chi2, n, tabla.shape, corregido=corregido), n


def cramers_v_desde_chi2(chi2, n, forma, *, corregido=True):
    """Calcula V de Cramér a partir de un contraste de Pearson ya calculado."""
    r, k = forma
    if n < 2 or min(r, k) < 2:
        return np.nan
    phi2 = chi2 / n
    if corregido:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r = r - (r - 1)**2 / (n - 1)
        k = k - (k - 1)**2 / (n - 1)
    denom = min(k - 1, r - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else np.nan


def matriz_cramers_v_bis(df, categoricas, max_categorias=30, min_pares=30):
    """Matriz V de Cramér; omite columnas con demasiadas categorías.

    Se recomienda agrupar primero diag_1/diag_2/diag_3 por familias ICD-9.
    La omisión no descarta variables: evita asociaciones engañosas por cardinalidad.
    """
    cols = list(categoricas)
    matriz = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    cardinalidad = df[cols].nunique(dropna=True)
    permitidas = [c for c in cols if 1 < cardinalidad[c] <= max_categorias]
    for i, a in enumerate(permitidas):
        matriz.loc[a, a] = 1.0
        for b in permitidas[i+1:]:
            valor, n = cramers_v(df[a], df[b])
            if n >= min_pares:
                matriz.loc[a, b] = matriz.loc[b, a] = valor
    return matriz

def matriz_cramers_v(df, categoricas, max_categorias=30, min_pares=30):
    """
    Devuelve la matriz de coeficientes V de Cramér y la matriz
    de cantidad de pares de observaciones válidas.

    No calcula asociaciones para variables constantes,
    variables que superan la cardinalidad máxima establecida
    o pares con una cantidad insuficiente de observaciones.
    """
    cols = list(categoricas)

    matriz = pd.DataFrame(
        np.nan, index=cols, columns=cols, dtype=float
    )

    # Cantidad de pares válidos
    valido = df[cols].notna().astype('int64')
    n_pares = valido.T @ valido

    # Filtro por cardinalidad
    cardinalidad = df[cols].nunique(dropna=True)

    permitidas = [
        c for c in cols
        if 1 < cardinalidad[c] <= max_categorias
    ]

    # Cálculo de V de Cramér
    for i, a in enumerate(permitidas):

        if n_pares.loc[a, a] >= min_pares:
            matriz.loc[a, a] = 1.0

        for b in permitidas[i+1:]:
            valor, n = cramers_v(df[a], df[b])

            n_pares.loc[a, b] = n_pares.loc[b, a] = n

            if n >= min_pares:
                matriz.loc[a, b] = matriz.loc[b, a] = valor

    return matriz, n_pares


def eta_cuadrado(categorica, numerica):
    """η² descriptivo: proporción de variabilidad de Y entre grupos de X."""
    pares = pd.DataFrame({'grupo': categorica, 'valor': pd.to_numeric(numerica, errors='coerce')}).dropna()
    n = len(pares)
    if n < 2 or pares['grupo'].nunique() < 2:
        return np.nan, n
    media = pares['valor'].mean()
    ss_total = ((pares['valor'] - media) ** 2).sum()
    if ss_total <= 0:
        return np.nan, n
    grupos = pares.groupby('grupo', observed=True)['valor'].agg(['mean', 'size'])
    ss_entre = (grupos['size'] * (grupos['mean'] - media) ** 2).sum()
    return float(np.clip(ss_entre / ss_total, 0, 1)), n


def matriz_eta_cuadrado(df, categoricas, numericas, max_categorias=30, min_pares=30):
    """Filas categóricas vs columnas numéricas. Omite alta cardinalidad."""
    cols_cat, cols_num = list(categoricas), list(numericas)
    matriz = pd.DataFrame(np.nan, index=cols_cat, columns=cols_num, dtype=float)
    for cat in cols_cat:
        cardinalidad = df[cat].nunique(dropna=True)
        if not 1 < cardinalidad <= max_categorias:
            continue
        for num in cols_num:
            valor, n = eta_cuadrado(df[cat], df[num])
            if n >= min_pares:
                matriz.loc[cat, num] = valor
    return matriz


def asociaciones_con_objetivo(df, numericas, categoricas, objetivo='readmitted',
                              max_categorias=30, min_pares=30):
    """Resume relaciones con un objetivo categórico sin recodificarlo.

    Para numéricas calcula η² (objetivo como factor); para categóricas V de Cramér.
    Cada medida se interpreta por separado (no comparar sus magnitudes directamente).
    """
    filas = []
    for col in numericas:
        if col == objetivo:
            continue
        valor, n = eta_cuadrado(df[objetivo], df[col])
        if n >= min_pares:
            filas.append({'Variable': col, 'Tipo': 'Numérica', 'Medida': 'Eta²',
                          'Asociación': valor, 'N': n})
    for col in categoricas:
        if col == objetivo or df[col].nunique(dropna=True) > max_categorias:
            continue
        valor, n = cramers_v(df[col], df[objetivo])
        if n >= min_pares:
            filas.append({'Variable': col, 'Tipo': 'Categórica', 'Medida': 'V de Cramér',
                          'Asociación': valor, 'N': n})
    return (pd.DataFrame(filas, columns=['Variable', 'Tipo', 'Medida', 'Asociación', 'N'])
              .sort_values(['Medida', 'Asociación'], ascending=[True, False])
              .reset_index(drop=True))


def frequency_table(df, variable, decimals=3, dropna=True):
    """
    Genera una tabla de frecuencias absolutas y relativas
    para una variable del dataset.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame que contiene la variable.
    variable : str
        Nombre de la variable a analizar.

    Returns
    -------
    pd.DataFrame
        Tabla de frecuencias absolutas y relativas (%),
        ordenada por los valores de la variable.
    """
    frequencies = pd.DataFrame({
        'Frecuencia absoluta': df[variable].value_counts(
            dropna=dropna
        ),
        'Frecuencia relativa (%)': df[variable].value_counts(
            normalize=True,
            dropna=dropna
        ) * 100
    }).sort_index()

    return frequencies.round(decimals)



def check_category_coverage(
    df: pd.DataFrame,
    columns: list,
    expected_categories: dict
) -> pd.DataFrame:
    """
    Compara las categorías esperadas con las categorías
    efectivamente observadas para cada variable.

    Los valores faltantes no se consideran categorías.
    """

    results = []

    for variable in columns:

        # Categorías efectivamente observadas
        observed = set(df[variable].dropna().unique())

        # Categorías esperadas
        expected = expected_categories.get(variable)

        # Caso en el que no se dispone de categorías esperadas
        if expected is None:
            results.append({
                'Variable': variable,
                'Categorías esperadas': None,
                'Categorías observadas': len(observed),
                'Categorías ausentes': None,
                'Categorías inesperadas': None,
                'Cobertura (%)': None
            })
            continue

        expected = set(expected)

        # Categorías esperadas que no aparecen en el dataset
        absent = expected - observed

        # Categorías observadas que no estaban contempladas
        unexpected = observed - expected

        # Porcentaje de categorías esperadas representadas
        coverage = (
            len(expected & observed) / len(expected) * 100
            if expected else None
        )

        results.append({
            'Variable': variable,
            'Categorías esperadas': len(expected),
            'Categorías observadas': len(observed),
            'Categorías ausentes': sorted(absent, key=str),
            'Categorías inesperadas': sorted(unexpected, key=str),
            'Cobertura (%)': (
                round(coverage, 2)
                if coverage is not None else None
            )
        })

    return pd.DataFrame(results)

def asociaciones_con_objetivo_binario(
    df,
    numericas,
    nominales,
    ordinales,
    binarias,
    objetivo="readmision_temprana",
    max_categorias=30,
    min_pares=30
):
    """
    Calcula las asociaciones entre las variables predictoras
    y una variable objetivo binaria.

    Medidas utilizadas:
        - Numéricas: correlación punto-biserial.
        - Nominales: V de Cramér.
        - Ordinales: V de Cramér.
        - Binarias: coeficiente Phi.

    Retorna un DataFrame con los coeficientes de asociación
    y la cantidad de pares de observaciones válidas.
    """

    if df[objetivo].nunique(dropna=True) != 2:
        raise ValueError("La variable objetivo debe ser binaria.")

    filas = []

    grupos = [
        (numericas, "Numérica", "Punto-biserial"),
        (nominales, "Nominal", "V de Cramér"),
        (ordinales, "Ordinal", "V de Cramér"),
        (binarias, "Binaria", "Phi")
    ]

    for variables, tipo, medida in grupos:

        for col in variables:

            if col == objetivo:
                continue

            cardinalidad = df[col].nunique(dropna=True)

            if cardinalidad <= 1:
                continue

            if medida == "Punto-biserial":

                valor, n = correlacion_punto_biserial(
                    df[objetivo], df[col]
                )

            elif medida == "V de Cramér":

                if cardinalidad > max_categorias:
                    continue

                valor, n = cramers_v(
                    df[col], df[objetivo]
                )

            elif medida == "Phi":

                valor, n = coeficiente_phi(
                    df[col], df[objetivo]
                )

            if n >= min_pares:
                filas.append({
                    "Variable": col,
                    "Tipo": tipo,
                    "Medida": medida,
                    "Asociación": valor,
                    "N": n
                })

    return pd.DataFrame(
        filas,
        columns=["Variable", "Tipo", "Medida", "Asociación", "N"]
    ).sort_values(
        ["Medida", "Asociación"],
        ascending=[True, False],
        key=lambda x: x.abs() if x.name == "Asociación" else x
    ).reset_index(drop=True)



def imputar_moda_por_paciente(
    df,
    variable,
    columna_paciente="patient_nbr",
    columna_encuentro="encounter_id",
    valor_desconocido="Desconocido"
):
    """
    Imputa valores faltantes mediante la moda única de los valores
    originalmente registrados en encuentros previos del mismo paciente.

    Se utiliza el orden creciente del identificador del encuentro
    como aproximación al orden cronológico.

    Ante empates o ausencia de información previa, asigna
    valor_desconocido.

    Conserva los valores originales y no utiliza valores previamente
    imputados para realizar nuevas imputaciones.
    """
    historial = (
        df[[columna_paciente, columna_encuentro, variable]]
        .sort_values([columna_paciente, columna_encuentro])
        .copy()
    )

    columna_imputada = f"{variable}_imputada"
    historial[columna_imputada] = historial[variable].astype(object)

    pacientes_con_faltantes = historial.loc[
        historial[variable].isna(),
        columna_paciente
    ].unique()

    for _, encuentros in historial[
        historial[columna_paciente].isin(pacientes_con_faltantes)
    ].groupby(columna_paciente):

        faltantes = encuentros[encuentros[variable].isna()]

        for idx, encuentro in faltantes.iterrows():

            anteriores = encuentros.loc[
                encuentros[columna_encuentro]
                < encuentro[columna_encuentro],
                variable
            ].dropna()

            modas = anteriores.mode()

            if len(modas) == 1:
                historial.loc[idx, columna_imputada] = modas.iloc[0]
            else:
                historial.loc[idx, columna_imputada] = valor_desconocido

    return historial


def resumen_imputacion(
    historial,
    variable,
    valor_desconocido="Desconocido"
):
    """
    Resume la cantidad y proporción de valores faltantes recuperados
    y asignados a la categoría Desconocido.
    """
    columna_imputada = f"{variable}_imputada"

    faltantes_originales = historial[variable].isna()

    recuperados = (
        faltantes_originales
        & historial[columna_imputada].notna()
        & historial[columna_imputada].ne(valor_desconocido)
    )

    no_recuperados = (
        faltantes_originales
        & historial[columna_imputada].eq(valor_desconocido)
    )

    resumen = pd.DataFrame({
        "Encuentros": [
            recuperados.sum(),
            no_recuperados.sum()
        ]
    }, index=[
        "Valores recuperados",
        "Valores asignados a Desconocido"
    ])

    total_faltantes = faltantes_originales.sum()

    resumen["Faltantes (%)"] = (
        100 * resumen["Encuentros"] / total_faltantes
        if total_faltantes else 0.0
    )

    resumen["Total (%)"] = (
        100 * resumen["Encuentros"] / len(historial)
        if len(historial) else 0.0
    )

    return resumen

def comparar_distribucion_imputacion(
    historial,
    variable,
    valor_desconocido="Desconocido"
):
    """
    Compara la distribución de una variable categórica antes
    y después de la imputación.
    """
    columna_imputada = f"{variable}_imputada"

    resumen = pd.DataFrame({
        "Antes de la imputación": (
            historial[variable]
            .astype(object)
            .fillna(valor_desconocido)
            .value_counts()
        ),
        "Después de la imputación": (
            historial[columna_imputada]
            .value_counts()
        )
    }).fillna(0).astype(int)

    resumen["Diferencia"] = (
        resumen["Después de la imputación"]
        - resumen["Antes de la imputación"]
    )

    return resumen
