"""Gráficos de la infografía por etapas (opción B).

Cada gráfico se calcula desde el dataset con las funciones de `helpers`, en dos pasos:
`calcular_*` devuelve las cifras y `graficar_*` dibuja la figura. La notebook
`graficos_etapas.ipynb` los ejecuta en orden y exporta los PNG y SVG a `graficos/etapas/`.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from helpers.eda_utils import detectar_faltantes_codificados, limpiar_faltantes_eda
from helpers.estilo_graficos import AZUL, AZUL_CLARO, CORAL, GRIS, TINTA, TURQUESA, VIOLETA
from helpers.preprocesamiento import (
    DESCONOCIDO, GRUPO, IDENTIFICADORES, OBJETIVO, cargar_datos_readmision, cargar_train_readmision,
    codificar_readmision_30_dias, crear_codificador, crear_preparacion_variables,
    excluir_fallecimientos, indices_remuestreo_hibrido, predictores_desde_encuentros,
    reglas_preparacion_readmision,
)
from helpers.seleccion_variables import seleccionar_variables

CARPETA = Path(__file__).resolve().parent / "graficos" / "etapas"
TURQUESA_CLARO = "#9BC9CA"
CLASE_0 = AZUL
CLASE_1 = CORAL

# Cortes de la variante entregada en el notebook 7 (los mismos que usa el 6 bis).
CORTES_FINALES = {
    "number_outpatient": "indicador_positivo",
    "number_emergency": "agrupar_desde_dos",
    "number_inpatient": "agrupar_desde_dos",
    "number_diagnoses": "indicador_nueve_o_mas",
}


def exportar(fig, nombre, carpeta=CARPETA):
    """Guarda la figura en PNG (300 dpi) y SVG."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / f"{nombre}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(carpeta / f"{nombre}.svg", bbox_inches="tight", facecolor="white")


def _limpiar_ejes(ax, *, x=True, y=True):
    for lado in ("top", "right", "left", "bottom"):
        ax.spines[lado].set_visible(False)
    if not x:
        ax.set_xticks([])
    if not y:
        ax.set_yticks([])
    ax.tick_params(length=0)


def _barras_con_nombre(ax, nombres, valores, colores, etiquetas, limite, left=None):
    """Barras horizontales con el nombre de la variable arriba de cada barra."""
    y = np.arange(len(nombres))[::-1] * 1.0
    ax.barh(y, valores, height=0.42, color=colores, left=left)
    for yi, nombre, total, etiqueta in zip(y, nombres, etiquetas[0], etiquetas[1]):
        ax.text(0, yi + 0.28, nombre, fontsize=8.5, family="monospace", color=GRIS, va="bottom")
        ax.text(total + limite * 0.02, yi, etiqueta, va="center", fontsize=9, fontweight="bold", color=TINTA)
    ax.set_xlim(0, limite)
    ax.set_ylim(-0.4, y.max() + 0.85)
    _limpiar_ejes(ax, x=False, y=False)


def _pct(valor, decimales=1):
    return f"{valor:.{decimales}f}".replace(".", ",") + " %"


def _miles(valor):
    return f"{valor:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

@dataclass
class DatosTrain:
    """Train exploratorio, train elegible y su preparación (como en los notebooks 6 y 6 bis)."""
    original: pd.DataFrame          # train con `readmitted` original (81.413 filas)
    elegible: pd.DataFrame          # sin fallecimientos y con objetivo binario (80.095 filas)
    preparado: pd.DataFrame         # variables preparadas (MICE, agrupaciones, conteos)
    reglas: dict
    seleccionadas: list
    resumen_seleccion: pd.DataFrame


def cargar_datos(ruta_csv):
    """Carga train y repite la preparación y la selección de variables del notebook 6."""
    original = cargar_train_readmision(ruta_csv)
    elegible = original.copy()
    elegible[OBJETIVO] = codificar_readmision_30_dias(elegible[OBJETIVO])
    elegible = excluir_fallecimientos(elegible)

    X = predictores_desde_encuentros(elegible)
    reglas = reglas_preparacion_readmision(X.columns)
    preparacion = crear_preparacion_variables(reglas)
    preparado = preparacion.fit_transform(X)
    faltantes = preparacion.named_steps["imputacion"].resumen_["Faltantes en ajuste (%)"]
    faltantes = faltantes + 100 * preparado.eq(DESCONOCIDO).mean()
    seleccionadas, resumen, *_ = seleccionar_variables(
        preparado, elegible[OBJETIVO], elegible[GRUPO], reglas,
        faltantes=faltantes, encuentros=elegible["encounter_id"],
    )
    return DatosTrain(original, elegible, preparado, reglas, seleccionadas, resumen)


# ---------------------------------------------------------------------------
# Etapa 1 · objetivo
# ---------------------------------------------------------------------------

def calcular_objetivo(ruta_csv):
    """Proporción de cada etiqueta de `readmitted` en el dataset completo."""
    datos = cargar_datos_readmision(ruta_csv)
    return 100 * datos[OBJETIVO].value_counts(normalize=True).reindex(["NO", ">30", "<30"])


def graficar_objetivo(proporciones):
    fig, ax = plt.subplots(figsize=(2.7, 0.95))
    colores = {"NO": "#C9D8E4", ">30": AZUL_CLARO, "<30": CLASE_1}
    inicio = 0
    for etiqueta, valor in proporciones.items():
        ax.barh(0, valor, left=inicio, height=0.62, color=colores[etiqueta],
                edgecolor="white", linewidth=1.5)
        clase = "clase 1" if etiqueta == "<30" else "clase 0"
        ax.text(inicio + valor / 2, -0.62, f"{etiqueta}\n{_pct(valor)}", ha="center", va="top",
                fontsize=9, color=CLASE_1 if etiqueta == "<30" else TINTA,
                fontweight="bold" if etiqueta == "<30" else "normal")
        inicio += valor
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.3, 0.35)
    _limpiar_ejes(ax, x=False, y=False)
    return fig


# ---------------------------------------------------------------------------
# Etapa 3 · faltantes y conteos de utilización
# ---------------------------------------------------------------------------

def calcular_faltantes(train_original, n=5):
    """% de faltantes explícitos ('?') y codificados ('Not Available', 'NULL'...) en train."""
    limpio = limpiar_faltantes_eda(train_original.drop(columns=[*IDENTIFICADORES, OBJETIVO]))
    explicitos = 100 * limpio.isna().mean()
    codificados = 100 * detectar_faltantes_codificados(limpio).mean()
    tabla = pd.DataFrame({"Explícito": explicitos}).join(codificados.rename("Codificado")).fillna(0)
    tabla["Total"] = tabla.sum(axis=1)
    return tabla.sort_values("Total", ascending=False).head(n)


def graficar_faltantes(tabla):
    fig, ax = plt.subplots(figsize=(2.7, 2.6))
    _barras_con_nombre(ax, tabla.index, tabla["Explícito"], TURQUESA,
                       (tabla["Total"], [_pct(v) for v in tabla["Total"]]), 118)
    y = np.arange(len(tabla))[::-1]
    ax.barh(y, tabla["Codificado"], left=tabla["Explícito"], height=0.42, color=TURQUESA_CLARO)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TURQUESA), plt.Rectangle((0, 0), 1, 1, color=TURQUESA_CLARO)],
              labels=["explícito (?)", "codificado"], loc="lower left", fontsize=8, handlelength=1, ncol=2,
              borderaxespad=0, bbox_to_anchor=(0, 1.0))
    return fig


def calcular_readmision_por_conteo(train_elegible, columna):
    """Tasa de readmisión <30 según el conteo agrupado en 0 / 1 / 2+."""
    niveles = train_elegible[columna].clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    tasas = 100 * train_elegible[OBJETIVO].groupby(niveles).mean()
    return tasas.reindex(["0", "1", "2+"]), 100 * train_elegible[OBJETIVO].mean()


def graficar_readmision_por_conteo(tasas, tasa_global, columna):
    fig, ax = plt.subplots(figsize=(2.7, 1.9))
    colores = ["#A9C3D6", "#6A97B6", CLASE_0]
    barras = ax.bar(tasas.index, tasas.values, width=0.66, color=colores)
    for barra, valor in zip(barras, tasas.values):
        ax.text(barra.get_x() + barra.get_width() / 2, valor + 0.6, _pct(valor), ha="center",
                fontsize=9.5, fontweight="bold", color=TINTA)
    ax.axhline(tasa_global, color=CLASE_1, lw=1.2, ls="--")
    ax.legend(handles=[plt.Line2D([], [], color=CLASE_1, lw=1.2, ls="--")],
              labels=[f"train: {_pct(tasa_global, 2)}"], loc="upper left", fontsize=8.5,
              handlelength=1.8, borderaxespad=0)
    ax.set_ylim(0, max(tasas) * 1.22)
    ax.set_xlabel(columna, fontsize=9, family="monospace", color=GRIS)
    ax.tick_params(axis="x", labelsize=9.5)
    _limpiar_ejes(ax, y=False)
    return fig


# ---------------------------------------------------------------------------
# Etapa 5 · selección por información mutua ajustada
# ---------------------------------------------------------------------------

def graficar_ami(resumen_seleccion, n=6):
    top = resumen_seleccion["MI ajustada"].head(n)
    fig, ax = plt.subplots(figsize=(2.7, 2.7))
    colores = [TURQUESA if v >= 0.005 else TURQUESA_CLARO for v in top.values]
    etiquetas = [f"{v:.4f}".replace(".", ",") for v in top.values]
    _barras_con_nombre(ax, top.index, top.values, colores, (top.values, etiquetas), top.max() * 1.3)
    return fig


# ---------------------------------------------------------------------------
# Etapa 6 · remuestreo híbrido
# ---------------------------------------------------------------------------

def calcular_remuestreo(y_train):
    """Clases antes y después de `indices_remuestreo_hibrido` (mismos parámetros que el 7)."""
    y = np.asarray(y_train)
    posiciones = indices_remuestreo_hibrido(y)
    despues = y[posiciones]
    return pd.DataFrame({
        "Clase 1": [(y == 1).sum(), (despues == 1).sum()],
        "Clase 0": [(y == 0).sum(), (despues == 0).sum()],
    }, index=["Antes", "Después"])


def graficar_remuestreo(conteos):
    fig, ax = plt.subplots(figsize=(2.7, 1.8))
    for i, (etapa, fila) in enumerate(conteos.iloc[::-1].iterrows()):
        ax.barh(i, fila["Clase 1"], height=0.55, color=CLASE_1, edgecolor="white", linewidth=1.5)
        ax.barh(i, fila["Clase 0"], left=fila["Clase 1"], height=0.55, color=CLASE_0,
                edgecolor="white", linewidth=1.5)
        total = fila.sum()
        ax.text(0, i + 0.33, f"{etapa}: {_miles(total)} filas · {_pct(100 * fila['Clase 1'] / total)} clase 1",
                va="bottom", fontsize=8.5, color=TINTA)
    ax.set_xlim(0, conteos.sum(axis=1).max() * 1.02)
    ax.set_ylim(-0.35, 1.75)
    ax.set_yticks([])
    _limpiar_ejes(ax, x=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASE_1), plt.Rectangle((0, 0), 1, 1, color=CLASE_0)],
              labels=["clase 1", "clase 0"], fontsize=8.5, ncol=2, loc="upper left",
              bbox_to_anchor=(0, 1.2), handlelength=1, borderaxespad=0)
    return fig


# ---------------------------------------------------------------------------
# Etapa 7 · UMAP + HDBSCAN (reproduce el mapa «UMAP · Después» del notebook 6 bis)
# ---------------------------------------------------------------------------

PERPLEJIDAD = 15
K_VECINOS = 3 * PERPLEJIDAD + 1


def matriz_preparada(datos):
    """Codificación final del 6 bis: variables seleccionadas con los cortes del notebook 7."""
    reglas_finales = {
        col: replace(datos.reglas[col], transformacion=CORTES_FINALES[col])
        if col in CORTES_FINALES else datos.reglas[col]
        for col in datos.seleccionadas
    }
    codificador = crear_codificador(reglas_finales)
    return np.ascontiguousarray(
        codificador.fit_transform(datos.preparado[datos.seleccionadas]).toarray(), dtype=np.float32,
    )


def calcular_umap(matriz):
    """Mismo grafo de vecinos y los mismos parámetros de UMAP que el notebook 6 bis."""
    from pynndescent import NNDescent
    from threadpoolctl import threadpool_limits
    from umap import UMAP

    indice = NNDescent(matriz, metric="euclidean", n_neighbors=K_VECINOS + 2,
                       random_state=42, n_jobs=8, low_memory=True)
    indices, distancias = indice.neighbor_graph
    n = len(matriz)
    ids = np.empty((n, K_VECINOS + 1), dtype=np.int32)
    dists = np.empty((n, K_VECINOS + 1), dtype=np.float32)
    for i in range(n):
        otros = np.flatnonzero(indices[i] != i)[:K_VECINOS]
        ids[i, 0], dists[i, 0] = i, 0
        ids[i, 1:], dists[i, 1:] = indices[i, otros], distancias[i, otros]
    with threadpool_limits(limits=2):
        return UMAP(
            n_neighbors=15, min_dist=0.1, random_state=42, n_jobs=1, n_epochs=200,
            metric="euclidean", precomputed_knn=(ids, dists, None),
        ).fit_transform(matriz)


def calcular_grupos(mapa):
    """HDBSCAN con tamaño mínimo del 1 % y grupos numerados por tamaño (G1 es el mayor)."""
    from sklearn.cluster import HDBSCAN

    islas = HDBSCAN(min_cluster_size=int(np.ceil(0.01 * len(mapa))), min_samples=15,
                    n_jobs=4).fit_predict(mapa)
    orden = pd.Series(islas[islas >= 0]).value_counts().index
    nombres = {isla: f"G{i}" for i, isla in enumerate(orden, start=1)}
    return pd.Series(islas).map(nombres).fillna("Sin asignar").to_numpy()


def resumir_grupos(grupos, y):
    tabla = pd.DataFrame({"Grupo": grupos, "y": np.asarray(y)})
    tabla = tabla[tabla["Grupo"] != "Sin asignar"]
    resumen = tabla.groupby("Grupo")["y"].agg(Encuentros="size", Readmision="mean")
    resumen["Readmision"] *= 100
    return resumen.sort_values("Encuentros", ascending=False)


def perfil_grupo(datos, grupos, grupo, columna, categoria):
    """% de encuentros del grupo (y del resto) con esa categoría en la variable."""
    serie = datos.preparado[columna] if columna in datos.preparado else datos.elegible[columna]
    serie = serie.reset_index(drop=True)
    dentro = grupos == grupo
    if isinstance(categoria, str):
        es_categoria = serie.astype("string").eq(categoria).to_numpy()
    else:
        es_categoria = serie.eq(categoria).to_numpy()
    return 100 * es_categoria[dentro].mean(), 100 * es_categoria[~dentro].mean()


def graficar_mapa_grupos(mapa, grupos, destacados, figsize=(4.4, 3.7), titulo=True, tamano_etiqueta=9):
    """UMAP preparado: los grupos destacados en color y los demás en gris."""
    fig, ax = plt.subplots(figsize=figsize)
    resto = ~np.isin(grupos, list(destacados))
    ax.scatter(*mapa[grupos == "Sin asignar"].T, s=0.6, color="#E3E8EC", linewidths=0, rasterized=True)
    ax.scatter(*mapa[resto & (grupos != "Sin asignar")].T, s=0.6, color="#C3CDD5", linewidths=0,
               rasterized=True)
    for grupo, (color, desplazamiento) in destacados.items():
        puntos = mapa[grupos == grupo]
        ax.scatter(*puntos.T, s=1.2, color=color, alpha=0.8, linewidths=0, rasterized=True)
        ax.annotate(grupo, xy=np.median(puntos, axis=0), xytext=desplazamiento,
                    textcoords="offset points", ha="center", va="center", fontsize=tamano_etiqueta,
                    fontweight="bold", color=color,
                    bbox=dict(fc="white", ec=color, lw=1, boxstyle="round,pad=0.25"),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
    ax.set_aspect("equal", adjustable="datalim")
    _limpiar_ejes(ax, x=False, y=False)
    n_grupos = len(set(grupos) - {"Sin asignar"})
    if titulo:
        ax.set_title(f"UMAP de train preparado · {n_grupos} grupos HDBSCAN", fontsize=10, loc="left", color=TINTA)
    return fig


def graficar_readmision_por_grupo(resumen, tasa_global, destacados):
    orden = resumen.sort_values("Readmision")
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    colores = [destacados.get(g, ("#C3CDD5",))[0] for g in orden.index]
    ax.barh(np.arange(len(orden)), orden["Readmision"], height=0.7, color=colores)
    for i, (grupo, fila) in enumerate(orden.iterrows()):
        if grupo in destacados:
            ax.text(fila["Readmision"] + 0.3, i, _pct(fila["Readmision"]), va="center", fontsize=7.5,
                    fontweight="bold", color=TINTA)
    ax.axvline(tasa_global, color=TINTA, lw=1, ls="--", zorder=0)
    ax.text(tasa_global + 0.25, len(orden) - 0.4, f"train {_pct(tasa_global, 2)}", fontsize=7.5,
            color=TINTA, va="center")
    ax.set_yticks(np.arange(len(orden)), orden.index, fontsize=7.5)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlim(0, orden["Readmision"].max() * 1.18)
    _limpiar_ejes(ax)
    ax.set_title("Readmisión <30 por grupo", fontsize=10, loc="left", color=TINTA)
    return fig


ETIQUETAS_PERFIL = {
    "age": "Edad", "race": "Grupo racial registrado", "insulin": "Insulina",
    "change": "Cambio de antidiabéticos", "diag_1": "Diagnóstico principal",
    "diag_2": "Diagnóstico secundario", "admission_type_id": "Tipo de ingreso",
    "discharge_disposition_id": "Destino al alta", "number_inpatient": "Internaciones previas",
    "number_emergency": "Urgencias previas", "number_outpatient": "Visitas ambulatorias previas",
}


def rasgos_grupos(datos, grupos, n_rasgos=3, minimo=0.20):
    """Rasgos de cada grupo con el criterio del 6 bis.

    Son las categorías presentes en al menos el 20 % del grupo y más frecuentes que en el resto,
    ordenadas por la diferencia de proporciones (una por variable).
    """
    perfiles = datos.elegible[["age", "race", "insulin", "change", "A1Cresult", "max_glu_serum"]].join(
        datos.preparado[[
            "diag_1", "diag_2", "admission_type_id", "discharge_disposition_id", "number_inpatient",
            "number_emergency", "number_outpatient", "num_medications_up", "num_medications_down",
        ]]
    ).reset_index(drop=True)
    for columna, etiqueta in [("A1Cresult", "A1C"), ("max_glu_serum", "Glucosa sérica")]:
        perfiles[etiqueta] = perfiles.pop(columna).replace({"None": "No solicitada", "Norm": "Normal"})
    arriba, abajo = perfiles.pop("num_medications_up").gt(0), perfiles.pop("num_medications_down").gt(0)
    perfiles["Cambios de dosis"] = np.select(
        [arriba & abajo, arriba, abajo],
        ["Aumentos y reducciones", "Algún aumento", "Alguna reducción"], default="Sin aumento ni reducción",
    )
    for columna in ["number_inpatient", "number_emergency", "number_outpatient"]:
        perfiles[columna] = perfiles[columna].map(lambda n: str(int(n)) if n < 2 else "2+")
    perfiles = perfiles.rename(columns=ETIQUETAS_PERFIL)

    filas = []
    for grupo in pd.unique(grupos[grupos != "Sin asignar"]):
        dentro = grupos == grupo
        rasgos = []
        for columna in perfiles:
            serie = perfiles[columna].astype("string").fillna("Sin dato")
            frecuencia = serie[dentro].value_counts(normalize=True)
            frecuencia_resto = serie[~dentro].value_counts(normalize=True)
            for categoria, proporcion in frecuencia.items():
                resto = frecuencia_resto.get(categoria, 0)
                if proporcion >= minimo and proporcion > resto:
                    rasgos.append((columna, categoria, proporcion, resto))
        vistas = set()
        for variable, categoria, proporcion, resto in sorted(rasgos, key=lambda x: x[2] - x[3], reverse=True):
            if variable in vistas:
                continue
            vistas.add(variable)
            filas.append({"Grupo": grupo, "Variable": variable, "Categoría": categoria,
                          "% grupo": 100 * proporcion, "% resto": 100 * resto})
            if len(vistas) == n_rasgos:
                break
    return pd.DataFrame(filas)
