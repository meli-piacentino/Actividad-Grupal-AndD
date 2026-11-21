
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import csv
from scipy.stats import chi2_contingency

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


def set_variable_types(df: pd.DataFrame, numeric_columns, ordinal_categories, nominal_categories) -> pd.DataFrame:
    """
    Ajusta los tipos de datos del DataFrame según la naturaleza
    de las variables del dataset.

    Las variables numéricas se mantienen como float64,
    las categóricas nominales se convierten a category
    y las categóricas ordinales a category con orden definido.
    """

    df = df.copy()

    # Ajustar variables numéricas
    df[numeric_columns] = df[numeric_columns].astype("float64")

    # Ajustar variables categóricas nominales
    df[nominal_categories] = df[nominal_categories].astype("category")

    # Ajustar variables categóricas ordinales
    for column, categories in ordinal_categories.items():

        # Verificar que no existan categorías inesperadas
        unexpected_values = set(df[column].dropna().unique()) - set(categories)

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

    resumen["Kurtosis"] = datos.kurt()
    resumen["Tipo de curtosis"] = resumen["Kurtosis"].apply(classify_kurtosis)

    resumen["Ceros (%)"] = (datos == 0).mean() * 100
    resumen["Varianza/Media"] = (
        datos.var() / datos.mean().replace(0, np.nan)
    )

    return resumen.round(3)

def limpiar_faltantes_eda(df, columnas=None):
    """Devuelve una copia convirtiendo '?' y cadenas vacías en NA.

    IMPORTANTE: conserva la categoría literal 'None' (prueba no realizada).
    Si pandas ya convirtió 'None' en NaN al importar, hay que releer el CSV.
    """
    datos = df.copy()
    columnas = list(datos.columns) if columnas is None else list(columnas)
    for col in columnas:
        if pd.api.types.is_object_dtype(datos[col]) or isinstance(datos[col].dtype, pd.StringDtype):
            texto = datos[col].astype('string').str.strip()
            es_faltante = texto.isin(['?', '']).fillna(False)
            datos.loc[es_faltante, col] = pd.NA
    return datos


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


def faltantes_por_grupo(df, variable, grupo, min_registros=30):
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
    return (salida.drop(columns='Tasa')
                  .sort_values('Faltantes (%)', ascending=False)
                  .reset_index(drop=True))


def matriz_faltantes(df, columnas=None):
    """Correlaciones phi entre indicadores binarios de ausencia (1=NA).

    Variables sin variación de faltantes producen NaN y se omiten.
    """
    columnas = list(df.columns) if columnas is None else list(columnas)
    mask = df[columnas].isna().astype(int)
    mask = mask.loc[:, mask.nunique() > 1]
    return mask.corr()


def matriz_spearman(df, numericas, min_periodos=20):
    """Devuelve matriz de Spearman y matriz N de pares completos."""
    datos = df[list(numericas)].apply(pd.to_numeric, errors='coerce')
    corr = datos.corr(method='spearman', min_periods=min_periodos)
    valido = datos.notna().astype('int64')
    n_pares = valido.T @ valido
    return corr, n_pares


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
    r, k = tabla.shape
    if r < 2 or k < 2:
        return np.nan, n
    try:
        chi2 = chi2_contingency(tabla, correction=False)[0]
    except ValueError:
        return np.nan, n
    phi2 = chi2 / n
    if corregido:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r = r - (r - 1)**2 / (n - 1)
        k = k - (k - 1)**2 / (n - 1)
    denom = min(k - 1, r - 1)
    return (float(np.sqrt(phi2 / denom)), n) if denom > 0 else (np.nan, n)


def matriz_cramers_v(df, categoricas, max_categorias=30, min_pares=30):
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