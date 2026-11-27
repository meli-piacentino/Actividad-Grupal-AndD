"""Agrupación clínica y por coocurrencia de los códigos ICD-9 del dataset."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import pairwise_distances, silhouette_score


COLUMNAS_DIAGNOSTICO = ("diag_1", "diag_2", "diag_3")
SIN_DIAGNOSTICO = "Sin diagnóstico registrado"
SIN_CLUSTER = "Sin cluster asignado"

# Strack et al. (2014), tabla 2. Los demás códigos observados quedan en Otros.
FAMILIAS_ICD9 = (
    ("Circulatorio", 390, 459, (785,)),
    ("Respiratorio", 460, 519, (786,)),
    ("Digestivo", 520, 579, (787,)),
    ("Diabetes", 250, 250, ()),
    ("Lesiones e intoxicaciones", 800, 999, ()),
    ("Musculoesquelético", 710, 739, ()),
    ("Genitourinario", 580, 629, (788,)),
    ("Neoplasias", 140, 239, ()),
)

CAPITULOS_ICD9 = (
    ("Enfermedades infecciosas y parasitarias", 1, 139),
    ("Neoplasias", 140, 239),
    ("Endocrino, nutricional, metabólico e inmunitario", 240, 248),
    ("Diabetes mellitus secundaria", 249, 249),
    ("Diabetes mellitus", 250, 250),
    ("Endocrino, nutricional, metabólico e inmunitario", 251, 279),
    ("Sangre y órganos hematopoyéticos", 280, 289),
    ("Trastornos mentales", 290, 319),
    ("Sistema nervioso y órganos de los sentidos", 320, 389),
    ("Circulatorio", 390, 459),
    ("Respiratorio", 460, 519),
    ("Digestivo", 520, 579),
    ("Genitourinario", 580, 629),
    ("Complicaciones del embarazo, parto y puerperio", 630, 679),
    ("Piel y tejido subcutáneo", 680, 709),
    ("Musculoesquelético y tejido conectivo", 710, 739),
    ("Anomalías congénitas", 740, 759),
    ("Afecciones perinatales", 760, 779),
    ("Síntomas, signos y afecciones mal definidas", 780, 799),
    ("Lesiones e intoxicaciones", 800, 999),
)


def normalizar_codigos_diagnostico(codigos):
    texto = codigos.astype("string").str.strip().str.upper()
    return texto.mask(texto.isin(["?", ""]))


def agrupar_familias_icd9(codigos, *, etiqueta_faltante=SIN_DIAGNOSTICO):
    """Clasifica códigos y permite conservar la ausencia como NA para imputarla."""
    texto = normalizar_codigos_diagnostico(codigos)
    raiz = texto.str.extract(r"^([0-9]{1,3})(?:\.[0-9]+)?$", expand=False).astype("Int64")
    familias = pd.Series("Otros", index=codigos.index, dtype="string")
    for familia, inicio, fin, extras in FAMILIAS_ICD9:
        coincide = raiz.between(inicio, fin) | raiz.isin(extras)
        familias.loc[coincide.fillna(False)] = familia
    return familias.mask(texto.isna(), etiqueta_faltante)


def agrupar_capitulos_icd9(codigos, *, etiqueta_faltante=SIN_DIAGNOSTICO):
    """
    Clasifica los códigos según los capítulos de ICD-9-CM,
    distinguiendo los códigos 249 y 250 como categorías
    independientes.
    """
    texto = normalizar_codigos_diagnostico(codigos)

    raiz = (
        texto
        .str.extract(r"^([0-9]{1,3})(?:\.[0-9]+)?$", expand=False)
        .astype("Int64")
    )

    capitulos = pd.Series(
        "Sin clasificar",
        index=codigos.index,
        dtype="string"
    )

    # Clasificación de códigos numéricos
    for capitulo, inicio, fin in CAPITULOS_ICD9:
        coincide = raiz.between(inicio, fin)
        capitulos.loc[coincide.fillna(False)] = capitulo

    # Códigos suplementarios V
    codigos_v = (
        texto
        .str.extract(r"^V([0-9]{2})(?:\.[0-9]+)?$", expand=False)
        .astype("Int64")
    )

    capitulos.loc[codigos_v.between(1, 91).fillna(False)] = (
        "Factores que influyen en el estado de salud"
    )

    # Códigos suplementarios E
    codigos_e = (
        texto
        .str.extract(r"^E([0-9]{3})(?:\.[0-9]+)?$", expand=False)
        .astype("Int64")
    )

    capitulos.loc[codigos_e.between(0, 999).fillna(False)] = (
        "Causas externas de lesiones e intoxicaciones"
    )

    return capitulos.mask(texto.isna(), etiqueta_faltante)


def agrupar_codigos_por_coocurrencia(diagnosticos, *, min_encuentros=30, candidatos_k=(3, 5, 7, 9, 12)):
    """Ajusta clusters de códigos con su contexto en los encuentros recibidos."""
    if min_encuentros < 1:
        raise ValueError("min_encuentros debe ser positivo.")

    codigos = diagnosticos.apply(normalizar_codigos_diagnostico)
    registros = (
        codigos.reset_index(drop=True).rename_axis("Encuentro")
        .melt(ignore_index=False, value_name="Código")
        .dropna(subset=["Código"]).reset_index()[["Encuentro", "Código"]]
        .drop_duplicates()
    )
    frecuencias = registros["Código"].value_counts().sort_index()
    suficientes = frecuencias.index[frecuencias >= min_encuentros]
    filas = registros[registros["Código"].isin(suficientes)]
    incidencia = csr_matrix(
        (np.ones(len(filas), dtype=np.int32),
         (filas["Encuentro"].to_numpy(), suficientes.get_indexer(filas["Código"]))),
        shape=(len(codigos), len(suficientes)),
    )
    coocurrencias = (incidencia.T @ incidencia).tocsr()
    coocurrencias.setdiag(0)
    coocurrencias.eliminate_zeros()
    con_contexto = coocurrencias.getnnz(axis=1) > 0
    codigos_modelados = suficientes[con_contexto]
    candidatos = sorted({k for k in candidatos_k if 2 <= k < len(codigos_modelados)})
    if not candidatos:
        raise ValueError("Se necesitan más códigos con coocurrencias o un k menor.")

    # El TF-IDF reduce el peso relativo de códigos que acompañan a muchos otros.
    perfiles = TfidfTransformer(sublinear_tf=True).fit_transform(coocurrencias[con_contexto])
    distancias = pairwise_distances(perfiles, metric="cosine")
    np.fill_diagonal(distancias, 0)

    evaluaciones, etiquetas_por_k = [], {}
    for k in candidatos:
        etiquetas = AgglomerativeClustering(
            n_clusters=k, metric="precomputed", linkage="average"
        ).fit_predict(distancias)
        tamanios = np.bincount(etiquetas)
        evaluaciones.append({
            "k": k,
            "Silhouette": silhouette_score(distancias, etiquetas, metric="precomputed"),
            "Cluster menor (códigos)": tamanios.min(),
            "Cluster mayor (códigos)": tamanios.max(),
        })
        etiquetas_por_k[k] = etiquetas

    evaluacion = pd.DataFrame(evaluaciones).set_index("k")
    k_elegido = int(evaluacion["Silhouette"].idxmax())
    resultado = frecuencias.rename("Encuentros en train").to_frame()
    resultado["Cluster"] = (
        pd.Series(etiquetas_por_k[k_elegido] + 1, index=codigos_modelados, dtype="Int64")
        .reindex(resultado.index)
    )
    return resultado, evaluacion, k_elegido


def aplicar_clusters_diagnostico(diagnosticos, agrupamiento):
    """Usa la asignación aprendida y distingue códigos sin grupo de faltantes."""
    mapa = "Cluster " + agrupamiento["Cluster"].dropna().astype("string")
    agrupados = {}
    for columna, codigos in diagnosticos.items():
        texto = normalizar_codigos_diagnostico(codigos)
        asignados = texto.map(mapa).astype("string").fillna(SIN_CLUSTER)
        agrupados[columna] = asignados.mask(texto.isna(), SIN_DIAGNOSTICO)
    return pd.DataFrame(agrupados, index=diagnosticos.index)
