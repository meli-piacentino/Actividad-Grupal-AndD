"""Partición por paciente y preprocesamiento para el dataset de readmisión."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from .agrupamiento import COLUMNAS_DIAGNOSTICO, agrupar_familias_icd9
from .eda_utils import (
    VALORES_FALTANTES_CODIFICADOS,
    limpiar_faltantes_eda,
    texto_para_faltantes,
)
from .imputacion import ImputadorMixto


OBJETIVO = "readmitted"
MAPA_READMISION_30_DIAS = {"NO": 0, ">30": 0, "<30": 1}
GRUPO = "patient_nbr"
IDENTIFICADORES = ("encounter_id", GRUPO)
COLUMNAS_NUMERICAS = (
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)
ORDEN_EDAD = tuple(f"[{edad}-{edad + 10})" for edad in range(0, 100, 10))
ORDEN_PESO = tuple(f"[{peso}-{peso + 25})" for peso in range(0, 200, 25)) + (">200",)


@dataclass(frozen=True)
class ReglaVariable:
    """Configura una variable mediante una regla que se puede reemplazar completa."""

    tratamiento: str
    imputacion: str | None = "auto"
    escalar: bool = True
    transformacion: str | None = None
    frecuencia_minima: int | float | None = 10
    orden: tuple[str, ...] = ()
    valores_faltantes: tuple[str, ...] = ()
    agrupacion: str | None = None


def reglas_base_variables(
    columnas, *, escalar_numericas=True, frecuencia_minima=10, agrupar_diagnosticos=True,
):
    """Devuelve reglas iniciales definidas por el diccionario y la revisión del EDA."""
    reglas = {}
    for columna in columnas:
        if columna in IDENTIFICADORES or columna == OBJETIVO:
            continue
        if columna in COLUMNAS_NUMERICAS:
            regla = ReglaVariable("numerica", escalar=escalar_numericas)
        elif columna == "age":
            regla = ReglaVariable("ordinal", orden=ORDEN_EDAD)
        else:
            usar_familias = agrupar_diagnosticos and columna in COLUMNAS_DIAGNOSTICO
            regla = ReglaVariable(
                "one_hot",
                frecuencia_minima=frecuencia_minima,
                valores_faltantes=VALORES_FALTANTES_CODIFICADOS.get(columna, ()),
                agrupacion="familias_icd9" if usar_familias else None,
            )
        reglas[columna] = regla
    return reglas


def excluir_variables(reglas, nombres):
    """Marca por nombre las variables que quedan fuera del pipeline."""
    reglas = dict(reglas)
    for nombre in nombres:
        if nombre not in reglas:
            raise ValueError(f"No hay una regla para la variable {nombre!r}.")
        reglas[nombre] = replace(reglas[nombre], tratamiento="excluir")
    return reglas


class FiltroCategoricasConstantes(TransformerMixin, BaseEstimator):
    """Excluye categóricas con menos de dos categorías observadas en el ajuste."""

    def __init__(self, activo=True):
        self.activo = activo

    def fit(self, X, y=None):
        distintas = X.select_dtypes(exclude=np.number).nunique()
        self.excluidas_ = distintas.index[distintas < 2].tolist() if self.activo else []
        self.conservadas_ = X.columns.drop(self.excluidas_)
        if self.conservadas_.empty:
            raise ValueError("El filtro de categóricas constantes dejó el conjunto sin variables.")
        return self

    def transform(self, X):
        check_is_fitted(self, "conservadas_")
        return X.loc[:, self.conservadas_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "conservadas_")
        return self.conservadas_.to_numpy()


def cargar_datos_readmision(ruta):
    """Lee el CSV y conserva el literal 'None' de los resultados de laboratorio."""
    return pd.read_csv(
        ruta,
        keep_default_na=False,
        na_values=["?", ""],
        dtype={columna: "object" for columna in COLUMNAS_DIAGNOSTICO},
        low_memory=False,
    )


def codificar_readmision_30_dias(readmitted):
    """Devuelve 1 para '<30' y 0 para 'NO' o '>30'."""
    objetivo = readmitted.map(MAPA_READMISION_30_DIAS)
    desconocidas = objetivo.isna()
    if desconocidas.any():
        raise ValueError(f"Etiquetas de readmisión inválidas: {readmitted[desconocidas].unique().tolist()}")
    return objetivo.astype("int8")


def crear_kfold_por_paciente(*, n_splits=5, random_state=42):
    """Crea un K-fold que agrupa por paciente y busca conservar las clases."""
    return StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )


def separar_train_test(datos, *, n_splits=5, random_state=42):
    """Reserva el primer fold y mantiene cada paciente en una sola partición."""
    if datos[[OBJETIVO, GRUPO]].isna().any().any():
        raise ValueError("La partición requiere un paciente y un objetivo en cada fila.")

    particion = crear_kfold_por_paciente(
        n_splits=n_splits, random_state=random_state
    )
    indices_train, indices_test = next(
        particion.split(datos, datos[OBJETIVO], groups=datos[GRUPO])
    )
    return datos.iloc[indices_train].copy(), datos.iloc[indices_test].copy()


def normalizar_predictores(X, *, reglas):
    """Aplica reglas del diccionario y tipos sin estimar parámetros."""
    prohibidas = X.columns.intersection([*IDENTIFICADORES, OBJETIVO])
    if len(prohibidas):
        raise ValueError(f"Separá identificadores y objetivo de X: {prohibidas.tolist()}")

    columnas = [columna for columna, regla in reglas.items() if regla.tratamiento != "excluir"]
    datos = limpiar_faltantes_eda(X.loc[:, columnas])
    for columna, valores in datos.items():
        regla = reglas[columna]
        texto = texto_para_faltantes(valores)
        texto = texto.mask(texto.isin(regla.valores_faltantes))
        if regla.agrupacion is not None:
            if regla.agrupacion != "familias_icd9" or regla.tratamiento == "numerica":
                raise ValueError(f"{columna}: agrupación no compatible con la regla.")
            texto = agrupar_familias_icd9(texto, etiqueta_faltante=pd.NA)
        if regla.tratamiento == "numerica":
            datos[columna] = pd.to_numeric(texto, errors="coerce").astype(float)
            if regla.imputacion is None and datos[columna].isna().any():
                raise ValueError(
                    f"{columna}: hay faltantes y la imputación está desactivada."
                )
        else:
            datos[columna] = texto.astype(object).where(texto.notna(), np.nan)

    return datos


def _log1p_conteos(valores):
    if (valores < 0).any().any():
        raise ValueError("La transformación log1p de conteos requiere valores no negativos.")
    return np.log1p(valores)


def _indicador_positivo(valores):
    return (valores > 0).astype(float).where(pd.notna(valores))


TRANSFORMACIONES_NUMERICAS = {
    "log1p": _log1p_conteos,
    "indicador_positivo": _indicador_positivo,
}


def _crear_transformador(columna, regla):
    if regla.tratamiento == "numerica":
        pasos = []
        if regla.transformacion is not None:
            if regla.transformacion not in TRANSFORMACIONES_NUMERICAS:
                raise ValueError(f"{columna}: transformación desconocida {regla.transformacion!r}.")
            pasos.append(("transformacion", FunctionTransformer(
                TRANSFORMACIONES_NUMERICAS[regla.transformacion],
                feature_names_out="one-to-one",
            )))
        if regla.escalar:
            pasos.append(("escalado", StandardScaler()))
        return Pipeline(pasos) if pasos else "passthrough"
    if regla.tratamiento == "one_hot":
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=regla.frecuencia_minima
        )
    if regla.tratamiento == "ordinal":
        if not regla.orden or len(regla.orden) != len(set(regla.orden)):
            raise ValueError(f"{columna}: la regla ordinal requiere un orden sin duplicados.")
        return OrdinalEncoder(
            categories=[[*regla.orden, np.nan]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
    raise ValueError(f"{columna}: tratamiento desconocido {regla.tratamiento!r}.")


def _nombres_normalizados(transformador, _nombres_entrada):
    reglas = transformador.kw_args["reglas"]
    return [columna for columna, regla in reglas.items() if regla.tratamiento != "excluir"]


def _columna_si_presente(columna, X):
    return [columna] if columna in X.columns else []


def crear_preprocesador(
    reglas, *, umbral_simple=0.05, max_iter=10, random_state=42,
    excluir_categoricas_constantes=True,
):
    """Construye un pipeline sin ajustar a partir de las reglas por variable."""
    reglas = dict(reglas)
    columnas_prohibidas = set(reglas) & {*IDENTIFICADORES, OBJETIVO}
    if columnas_prohibidas:
        raise ValueError(f"Las reglas solo aplican a predictores: {sorted(columnas_prohibidas)}")
    transformadores = [
        (
            f"var_{columna}", _crear_transformador(columna, regla),
            partial(_columna_si_presente, columna),
        )
        for columna, regla in reglas.items()
        if regla.tratamiento != "excluir"
    ]
    if not transformadores:
        raise ValueError("Definí al menos una regla para una variable que quieras usar.")

    return Pipeline([
        ("normalizacion", FunctionTransformer(
            normalizar_predictores,
            kw_args={"reglas": reglas},
            feature_names_out=_nombres_normalizados,
        )),
        ("filtro_constantes", FiltroCategoricasConstantes(excluir_categoricas_constantes)),
        ("imputacion", ImputadorMixto(
            {
                columna: regla.imputacion
                for columna, regla in reglas.items() if regla.tratamiento != "excluir"
            },
            umbral_simple=umbral_simple, max_iter=max_iter,
            random_state=random_state,
        )),
        ("por_variable", ColumnTransformer(
            transformadores, sparse_threshold=1.0, verbose_feature_names_out=False
        )),
    ])
