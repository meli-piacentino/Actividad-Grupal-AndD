"""Referencia de preparación compartida por los notebooks 6 y 7.

El notebook 6 recorre estos pasos uno por uno. El notebook 7 llama a
``construir_referencia`` para partir del mismo estado sin repetir las celdas.
"""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA

from helpers.estilo_graficos import AZUL, GRIS, TURQUESA
from helpers.preprocesamiento import (
    DESCONOCIDO, GRUPO, IDENTIFICADORES, OBJETIVO,
    cargar_particiones_readmision, crear_codificador, excluir_fallecimientos, crear_preparacion_variables,
    derivar_predictores_readmision, indices_remuestreo_hibrido, reglas_preparacion_readmision,
)
from helpers.seleccion_variables import seleccionar_variables

UMBRAL_VARIANZA = 0.90


def reconstruccion_por_clase(matriz, proyeccion, pca_ajustado, etiquetas):
    errores = {}
    for clase in (0, 1):
        mascara = etiquetas.eq(clase).to_numpy()
        observados = matriz[mascara]
        reconstruidos = pca_ajustado.inverse_transform(proyeccion[mascara])
        error = np.square(observados - reconstruidos).sum()
        variacion = np.square(observados - pca_ajustado.mean_).sum()
        errores[clase] = {
            "Encuentros": int(mascara.sum()),
            "Error cuadrático medio": error / observados.size,
            "Variación sin reconstruir (%)": 100 * error / variacion,
        }
    return pd.DataFrame.from_dict(errores, orient="index").rename_axis("Clase")


def ajustar_pca(matriz_train, matriz_test, etiquetas_train, umbral):
    train_denso = matriz_train.toarray() if issparse(matriz_train) else matriz_train
    test_denso = matriz_test.toarray() if issparse(matriz_test) else matriz_test
    modelo = PCA(n_components=umbral, svd_solver="full")
    proyeccion_train = modelo.fit_transform(train_denso)
    proyeccion_test = modelo.transform(test_denso)

    acumulada = modelo.explained_variance_ratio_.cumsum()
    assert acumulada[-1] >= umbral
    assert len(acumulada) == 1 or acumulada[-2] < umbral
    reconstruccion = reconstruccion_por_clase(train_denso, proyeccion_train, modelo, etiquetas_train)
    return modelo, proyeccion_train, proyeccion_test, acumulada, reconstruccion


def graficar_varianza_acumulada(curvas, umbral):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (nombre, acumulada) in enumerate(curvas.items()):
        color, estilo = ((AZUL, "-"), (TURQUESA, "--"))[i]
        ax.plot(range(1, len(acumulada) + 1), 100 * acumulada, color=color, linestyle=estilo,
                linewidth=2.5, label=f"{nombre} · {len(acumulada)} componentes")
        ax.scatter(len(acumulada), 100 * acumulada[-1], color=color, s=28, zorder=3)
    ax.axhline(100 * umbral, color=GRIS, linestyle=":", label=f"Umbral del {umbral:.0%}")
    ax.set(title="Compresión de las variables con PCA", xlabel="Componentes retenidas",
           ylabel="Varianza acumulada (%)", ylim=(0, 100))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def memoria_mib(matriz):
    if issparse(matriz):
        bytes_matriz = matriz.data.nbytes + matriz.indices.nbytes + matriz.indptr.nbytes
    else:
        bytes_matriz = matriz.nbytes
    return bytes_matriz / 1024**2


def construir_referencia(ruta_csv, umbral_varianza=UMBRAL_VARIANZA):
    """Reproduce la referencia del notebook 6: selección, codificación, PCA y remuestreo."""
    train, test = map(excluir_fallecimientos, cargar_particiones_readmision(ruta_csv))
    X_train = derivar_predictores_readmision(train.drop(columns=[*IDENTIFICADORES, OBJETIVO]))
    X_test = derivar_predictores_readmision(test.drop(columns=[*IDENTIFICADORES, OBJETIVO]))
    y_train, y_test = train[OBJETIVO], test[OBJETIVO]

    reglas = reglas_preparacion_readmision(X_train.columns)
    preparacion = crear_preparacion_variables(reglas)
    train_original = preparacion.fit_transform(X_train)
    test_original = preparacion.transform(X_test)

    faltantes_train = preparacion.named_steps["imputacion"].resumen_["Faltantes en ajuste (%)"]
    faltantes_train = faltantes_train + 100 * train_original.eq(DESCONOCIDO).mean()
    seleccionadas, resumen_seleccion, asociaciones, _ = seleccionar_variables(
        train_original, y_train, train[GRUPO], reglas, faltantes=faltantes_train,
        encuentros=train["encounter_id"],
    )
    if not seleccionadas:
        raise ValueError("La selección dejó el conjunto sin variables.")

    codificador = crear_codificador({columna: reglas[columna] for columna in seleccionadas})
    X_train_preparado = codificador.fit_transform(train_original[seleccionadas])
    X_test_preparado = codificador.transform(test_original[seleccionadas])
    pca, X_train_pca, X_test_pca, varianza_acumulada, error_por_clase = ajustar_pca(
        X_train_preparado, X_test_preparado, y_train, umbral_varianza,
    )
    indices_remuestreo = indices_remuestreo_hibrido(y_train)
    return SimpleNamespace(
        train=train, test=test, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        metadatos_train=train.loc[:, list(IDENTIFICADORES)],
        metadatos_test=test.loc[:, list(IDENTIFICADORES)],
        reglas=reglas, preparacion=preparacion,
        train_original=train_original, test_original=test_original,
        seleccionadas=seleccionadas, codificador=codificador,
        X_train_preparado=X_train_preparado, X_test_preparado=X_test_preparado,
        nombres_variables=codificador.get_feature_names_out(),
        umbral_varianza=umbral_varianza, pca=pca,
        X_train_pca=X_train_pca, X_test_pca=X_test_pca,
        varianza_acumulada=varianza_acumulada, error_por_clase=error_por_clase,
        nombres_pca=pca.get_feature_names_out(), indices_remuestreo=indices_remuestreo,
    )
