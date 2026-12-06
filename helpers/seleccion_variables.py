"""Selección univariada y análisis de redundancia con los encuentros de train."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import (
    chi2_contingency, fisher_exact, kendalltau, levene, mannwhitneyu, shapiro, ttest_ind,
)
from sklearn.feature_selection import f_classif
from sklearn.metrics import adjusted_mutual_info_score, mutual_info_score

from .eda_utils import cramers_v, cramers_v_desde_chi2, eta_cuadrado, matriz_kendall, matriz_spearman


ORDEN_RESULTADOS = {
    "A1Cresult": ("Norm", ">7", ">8"),
    "max_glu_serum": ("Norm", ">200", ">300"),
}


def _rangos_ordinales(datos, reglas):
    ordenes = {
        columna: regla.orden
        for columna, regla in reglas.items()
        if regla.tratamiento == "ordinal"
    }
    ordenes.update(ORDEN_RESULTADOS)
    return pd.DataFrame({
        # Los resultados de laboratorio ya llegan como rango numérico desde la preparación.
        columna: datos[columna].astype(float) if pd.api.types.is_numeric_dtype(datos[columna])
        else datos[columna].map({nivel: rango for rango, nivel in enumerate(orden)})
        for columna, orden in ordenes.items()
        if columna in datos
    }, index=datos.index)


def _asociaciones_predictores(datos, reglas, rangos):
    numericas = [c for c in datos if reglas[c].tratamiento == "numerica"]
    nominales = [c for c in datos if reglas[c].tratamiento in {"one_hot", "binaria"} and c not in rangos]
    escalas = pd.concat([datos[numericas], rangos], axis=1)
    spearman, n_spearman = matriz_spearman(escalas, numericas)
    kendall, n_kendall = matriz_kendall(escalas, escalas.columns)

    filas = []
    for a, b in combinations(numericas, 2):
        filas.append((a, b, "Spearman", spearman.at[a, b], n_spearman.at[a, b], True))
    for a, b in combinations(escalas, 2):
        if a in rangos or b in rangos:
            n = n_kendall.at[a, b]
            # Una asociación condicionada a una prueba no cubre toda la cohorte.
            filas.append((a, b, "Kendall τ-b", kendall.at[a, b], n, n == len(datos)))
    for a, b in combinations(nominales, 2):
        magnitud, n = cramers_v(datos[a], datos[b])
        filas.append((a, b, "V de Cramér", magnitud, n, True))
    return pd.DataFrame(filas, columns=[
        "Variable 1", "Variable 2", "Método", "Asociación", "Pares", "Usar para redundancia",
    ])


def _indices_primer_ingreso(pacientes, encuentros):
    """Menor encounter_id por paciente; aproxima el primer encuentro disponible sin fechas."""
    if not pacientes.index.equals(encuentros.index) or not pacientes.index.is_unique:
        raise ValueError("Pacientes y encuentros deben tener índices únicos y alineados.")
    orden = pd.to_numeric(encuentros, errors="raise")
    if (pacientes.isna().any() or orden.isna().any()
            or not np.isfinite(orden).all() or orden.duplicated().any()):
        raise ValueError("Se requieren pacientes no nulos y encounter_id únicos y no nulos.")
    return pd.DataFrame({"Paciente": pacientes, "Encuentro": orden}).sort_values(
        "Encuentro", kind="stable"
    ).drop_duplicates("Paciente").index


def _supuestos_numericos(valores, objetivo):
    muestras = [valores[objetivo.eq(clase)].dropna() for clase in (0, 1)]
    controles = {"N (0)": len(muestras[0]), "N (1)": len(muestras[1]),
                 "p Shapiro (mín.)": np.nan, "p Levene": np.nan}
    if all(len(muestra) >= 3 and muestra.nunique() > 1 for muestra in muestras):
        # Shapiro no garantiza precisión del p con más de 5.000 observaciones.
        controles["p Shapiro (mín.)"] = min(
            shapiro(muestra.sample(n=min(5000, len(muestra)), random_state=42)).pvalue
            for muestra in muestras
        )
        controles["p Levene"] = levene(*muestras, center="median").pvalue
    return controles


def _contraste_numerico(valores, objetivo, controles=None):
    muestras = [valores[objetivo.eq(clase)].dropna() for clase in (0, 1)]
    efecto, n = eta_cuadrado(objetivo, valores)
    if min(map(len, muestras)) < 2 or valores.nunique() < 2:
        return "Sin contraste", np.nan, "η²", efecto, n
    controles = _supuestos_numericos(valores, objetivo) if controles is None else controles
    if controles["p Shapiro (mín.)"] > 0.05:
        if controles["p Levene"] > 0.05:
            _, p = f_classif(valores.dropna().to_frame(), objetivo.loc[valores.dropna().index])
            return "ANOVA", p[0], "η²", efecto, n
        p = ttest_ind(*muestras, equal_var=False).pvalue
        return "Welch", p, "η²", efecto, n
    u, p = mannwhitneyu(muestras[1], muestras[0], alternative="two-sided")
    efecto = 2 * u / (len(muestras[0]) * len(muestras[1])) - 1
    return "Mann–Whitney", p, "r biserial de rangos", efecto, n


def _contraste_nominal(valores, objetivo):
    tabla = pd.crosstab(valores, objetivo)
    n = int(tabla.to_numpy().sum())
    if min(tabla.shape) < 2:
        return "Sin contraste", np.nan, "V de Cramér", np.nan, n
    resultado = chi2_contingency(tabla, correction=False)
    efecto = cramers_v_desde_chi2(resultado.statistic, n, tabla.shape)
    if resultado.expected_freq.min() >= 5:
        return "χ²", resultado.pvalue, "V de Cramér", efecto, n
    if tabla.shape == (2, 2):
        return "Fisher", fisher_exact(tabla).pvalue, "V de Cramér", efecto, n
    return "χ² sin soporte suficiente", np.nan, "V de Cramér", efecto, n


def _contrastes_por_paciente(datos, objetivo, pacientes, encuentros, reglas, rangos):
    indices = _indices_primer_ingreso(pacientes, encuentros)
    muestra = datos.loc[indices]
    y = objetivo.loc[indices]
    filas, supuestos = {}, {}
    for columna, valores in muestra.items():
        tratamiento = reglas[columna].tratamiento
        if tratamiento == "numerica":
            controles = _supuestos_numericos(valores, y)
            filas[columna] = _contraste_numerico(valores, y, controles)
        elif columna in rangos:
            ordinal = rangos.loc[indices, columna].dropna()
            if ordinal.nunique() > 1 and y.loc[ordinal.index].nunique() == 2:
                tau, p = kendalltau(ordinal, y.loc[ordinal.index], variant="b")
                filas[columna] = ("Kendall", p, "τ-b", tau, len(ordinal))
            else:
                filas[columna] = ("Sin contraste", np.nan, "τ-b", np.nan, len(ordinal))
            controles = {}
        else:
            filas[columna] = _contraste_nominal(valores, y)
            tabla = pd.crosstab(valores, y)
            controles = {"Esperadas mín.": np.nan, "Celdas esperadas <5": np.nan}
            if min(tabla.shape) >= 2:
                esperadas = np.outer(tabla.sum(axis=1), tabla.sum(axis=0)) / tabla.to_numpy().sum()
                controles = {"Esperadas mín.": esperadas.min(),
                             "Celdas esperadas <5": int((esperadas < 5).sum())}
        supuestos[columna] = controles
    contrastes = pd.DataFrame.from_dict(filas, orient="index", columns=[
        "Contraste", "p descriptivo", "Medida de efecto", "Efecto", "N del contraste",
    ])
    return contrastes, pd.DataFrame.from_dict(supuestos, orient="index").reindex(contrastes.index)


def seleccionar_variables(datos, objetivo, pacientes, reglas, *, faltantes, encuentros, umbral=0.90):
    """Devuelve selección, resumen, asociaciones y controles de los contrastes por paciente."""
    if not datos.index.equals(objetivo.index) or not datos.index.equals(pacientes.index):
        raise ValueError("Predictores, etiquetas y pacientes deben tener el mismo índice.")
    rangos = _rangos_ordinales(datos, reglas)
    asociaciones = _asociaciones_predictores(datos, reglas, rangos)
    contrastes, supuestos = _contrastes_por_paciente(datos, objetivo, pacientes, encuentros, reglas, rangos)

    filas = []
    for columna, valores in datos.items():
        codigos, niveles = pd.factorize(valores)
        mi = mutual_info_score(objetivo, codigos)
        ami = adjusted_mutual_info_score(objetivo, codigos) if len(niveles) > 1 else 0.0
        filas.append((columna, faltantes[columna], mi, ami))
    resumen = pd.DataFrame(filas, columns=["Variable", "Faltantes (%)", "MI", "MI ajustada"])
    resumen = resumen.sort_values(
        ["MI ajustada", "Faltantes (%)", "Variable"], ascending=[False, True, True]
    ).set_index("Variable")

    altas = asociaciones.loc[
        asociaciones["Usar para redundancia"] & asociaciones["Asociación"].abs().ge(umbral)
    ]
    pares_redundantes = {
        frozenset((a, b)) for a, b in altas[["Variable 1", "Variable 2"]].itertuples(index=False)
    }
    seleccionadas, decisiones = [], {}
    for columna, puntuacion in resumen["MI ajustada"].items():
        if puntuacion <= 0:
            decisiones[columna] = "MI ajustada ≤ 0"
            continue
        redundante = next(
            (otra for otra in seleccionadas if frozenset((columna, otra)) in pares_redundantes),
            None,
        )
        decisiones[columna] = f"Redundante con {redundante}" if redundante else "Seleccionada"
        if redundante is None:
            seleccionadas.append(columna)

    resumen["Decisión"] = pd.Series(decisiones)
    return seleccionadas, resumen.join(contrastes), asociaciones, supuestos
