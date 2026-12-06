"""Partición por paciente y preprocesamiento para el dataset de readmisión."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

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
    imputar_moda_por_paciente,
    limpiar_faltantes_eda,
    texto_para_faltantes,
)
from .imputacion import ImputadorMixto


OBJETIVO = "readmitted"
MAPA_READMISION_30_DIAS = {"NO": 0, ">30": 0, "<30": 1}
GRUPO = "patient_nbr"
ARCHIVO_PACIENTES_TEST = "pacientes_test.csv"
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
CONTEOS_TRATAMIENTO = (
    "num_diabetes_medications",
    "num_medications_up",
    "num_medications_down",
)
MEDICAMENTOS_ANTIDIABETICOS = (
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
)
FAMILIAS_ANTIDIABETICOS_ORALES = {
    "biguanidas": {"metformin"},
    "sulfonilureas": {
        "acetohexamide", "chlorpropamide", "glimepiride", "glipizide", "glyburide",
        "tolazamide", "tolbutamide",
    },
    "glinidas": {"nateglinide", "repaglinide"},
    "tiazolidinedionas": {"pioglitazone", "rosiglitazone", "troglitazone"},
}
ESTADOS_USO_MEDICAMENTO = ("Steady", "Up", "Down")
# Los orales se resumen como administrado o no; insulin conserva sus cuatro estados.
ANTIDIABETICOS_ORALES = tuple(m for m in MEDICAMENTOS_ANTIDIABETICOS if m != "insulin")
# Orden clínico de los resultados medidos. `None` (prueba no solicitada) queda fuera del orden.
PRUEBAS_LABORATORIO = {
    "A1Cresult": ("Norm", ">7", ">8"),
    "max_glu_serum": ("Norm", ">200", ">300"),
}
SUFIJO_MEDIDO = "_medido"
NIVELES_BINARIOS = {
    **dict.fromkeys(ANTIDIABETICOS_ORALES, ("No", "Sí")),
    **{f"{prueba}{SUFIJO_MEDIDO}": ("No", "Sí") for prueba in PRUEBAS_LABORATORIO},
    "change": ("No", "Ch"),
    "gender": ("Female", "Male"),
}
ORDEN_EDAD = tuple(f"[{edad}-{edad + 10})" for edad in range(0, 100, 10))
ORDEN_PESO = tuple(f"[{peso}-{peso + 25})" for peso in range(0, 200, 25)) + (">200",)
DESCONOCIDO = "Desconocido"
NO_APLICA = "No aplica"
OTROS = "Otros"

# Agrupaciones del diccionario administrativo y del notebook 4.
MAPAS_ADMISION = {
    "admission_type_id": {
        "1": "Emergency", "2": "Urgent", "3": "Elective",
        "4": "Newborn", "7": "Trauma Center",
    },
    "admission_source_id": {
        "1": "Referral", "2": "Referral", "3": "Referral",
        "4": "Transfer from a hospital", "5": "Transfer from SNF",
        "6": "Transfer from another health care facility", "7": "Emergency Room",
        "8": "Court/Law Enforcement", "10": "Transfer from Critical Access Hospital",
        "11": "Birth / Neonatal", "12": "Birth / Neonatal",
        "13": "Birth / Neonatal", "14": "Birth / Neonatal",
        "18": "Home health agency", "19": "Home health agency",
        "22": "Hospital inpatient transfer / separate claim",
        "23": "Birth / Neonatal", "24": "Birth / Neonatal",
        "25": "Transfer from Ambulatory Surgery Center", "26": "Transfer from Hospice",
    },
    # Los fallecimientos (11, 19, 20, 21) se excluyen de la cohorte antes de llegar aquí.
    "discharge_disposition_id": {
        "1": "Home", "6": "Home with healthcare", "8": "Home with healthcare",
        "2": "Hospital transfer", "10": "Hospital transfer", "29": "Hospital transfer",
        "3": "Nursing and intermediate care facility", "4": "Nursing and intermediate care facility",
        "24": "Nursing and intermediate care facility",
        "5": "Other healthcare institution", "30": "Other healthcare institution",
        "7": "Left AMA", "9": "Inpatient admission",
        "12": "Still patient or expected to return",
        "13": "Hospice / home", "14": "Hospice / medical facility", "15": "Swing bed",
        "16": "Outpatient services", "17": "Outpatient services",
        "22": "Rehabilitation facility", "23": "Long term care hospital",
        "27": "Federal healthcare facility", "28": "Psychiatric hospital",
    },
}
# Destinos al alta con la palabra `Expired` en IDS_mapping.csv.
CODIGOS_FALLECIMIENTO = (11, 19, 20, 21)


@dataclass(frozen=True)
class ReglaVariable:
    """Configura una variable mediante una regla que se puede reemplazar completa."""

    tratamiento: str
    imputacion: str | None = "auto"
    escalar: bool | None = None
    transformacion: str | None = None
    frecuencia_minima: int | float | None = 10
    orden: tuple[str, ...] = ()
    valores_faltantes: tuple[str, ...] = ()
    agrupacion: str | None = None
    relleno: str | None = None


def reglas_base_variables(
    columnas, *, escalar_numericas=True, frecuencia_minima=10, agrupar_diagnosticos=True,
):
    """Devuelve reglas iniciales definidas por el diccionario y la revisión del EDA."""
    reglas = {}
    for columna in columnas:
        if columna in IDENTIFICADORES or columna == OBJETIVO:
            continue
        if columna in (*COLUMNAS_NUMERICAS, *CONTEOS_TRATAMIENTO):
            regla = ReglaVariable("numerica", escalar=escalar_numericas)
        elif columna == "age":
            regla = ReglaVariable("ordinal", orden=ORDEN_EDAD)
        elif columna in PRUEBAS_LABORATORIO:
            # Resultado ordinal como rango numérico: la mediana de train cubre las pruebas
            # no solicitadas y el indicador `<prueba>_medido` conserva esa ausencia.
            regla = ReglaVariable(
                "ordinal", orden=PRUEBAS_LABORATORIO[columna], imputacion="median",
                escalar=escalar_numericas,
            )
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


def reglas_preparacion_readmision(columnas):
    """Define el tratamiento final de los predictores de readmisión."""
    reglas = reglas_base_variables(columnas, frecuencia_minima=None)
    exclusiones = {"weight", "examide", "citoglipton", "diabetesMed"}
    reglas = excluir_variables(reglas, exclusiones.intersection(reglas))
    for columna, regla in reglas.items():
        if regla.tratamiento == "numerica":
            reglas[columna] = replace(regla, imputacion="median")
        elif regla.tratamiento == "ordinal":
            imputacion = "median" if _ordinal_por_rango(regla) else "most_frequent"
            reglas[columna] = replace(regla, imputacion=imputacion, escalar=True)
        elif columna in NIVELES_BINARIOS:
            reglas[columna] = replace(
                regla, tratamiento="binaria", orden=NIVELES_BINARIOS[columna],
                imputacion="most_frequent",
            )
        elif columna in {"medical_specialty", "payer_code"}:
            reglas[columna] = replace(
                regla, imputacion="mice", agrupacion="categorias_raras", frecuencia_minima=0.005,
            )
        elif regla.tratamiento == "one_hot":
            opciones = {}
            if columna in MAPAS_ADMISION:
                opciones["agrupacion"] = "admision"
            elif columna in COLUMNAS_DIAGNOSTICO:
                opciones["agrupacion"] = "diagnosticos_icd9"
            reglas[columna] = replace(regla, imputacion=None, relleno=DESCONOCIDO, **opciones)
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


class AgrupadorCategoriasRaras(TransformerMixin, BaseEstimator):
    """Aprende qué categorías tienen soporte suficiente en train."""

    def __init__(self, frecuencias):
        self.frecuencias = frecuencias

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.categorias_frecuentes_ = {}
        for columna, minimo in self.frecuencias.items():
            frecuencias = X[columna].value_counts(normalize=True)
            frecuentes = frecuencias[frecuencias >= minimo].index
            self.categorias_frecuentes_[columna] = frecuentes.union([DESCONOCIDO])
        return self

    def transform(self, X):
        check_is_fitted(self, "categorias_frecuentes_")
        datos = X.copy()
        for columna, frecuentes in self.categorias_frecuentes_.items():
            datos[columna] = X[columna].where(X[columna].isna() | X[columna].isin(frecuentes), OTROS)
        return datos

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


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


def _cargar_cohorte_y_mascara_test(ruta):
    """Recupera la asignación de pacientes guardada por el notebook 1."""
    datos = cargar_datos_readmision(ruta)
    ruta_pacientes = Path(ruta).with_name(ARCHIVO_PACIENTES_TEST)
    if not ruta_pacientes.is_file():
        raise FileNotFoundError(f"Ejecutá el notebook 1 para generar {ruta_pacientes}.")

    pacientes_test = pd.read_csv(ruta_pacientes, dtype={GRUPO: "int64"})[GRUPO]
    if pacientes_test.empty or pacientes_test.duplicated().any():
        raise ValueError("La lista de pacientes de test debe ser no vacía y sin duplicados.")
    if datos[GRUPO].isna().any() or not pacientes_test.isin(datos[GRUPO]).all():
        raise ValueError("Los identificadores de paciente no coinciden con la partición guardada.")

    es_test = datos[GRUPO].isin(pacientes_test)
    if es_test.all():
        raise ValueError("La partición guardada deja train vacío.")
    return datos, es_test


def cargar_train_readmision(ruta):
    """Devuelve solo train con las etiquetas originales para el EDA."""
    datos, es_test = _cargar_cohorte_y_mascara_test(ruta)
    return datos.loc[~es_test].copy()


def cargar_particiones_readmision(ruta):
    """Devuelve las particiones guardadas, con el objetivo binario para modelado."""
    datos, es_test = _cargar_cohorte_y_mascara_test(ruta)
    datos[OBJETIVO] = codificar_readmision_30_dias(datos[OBJETIVO])
    return datos.loc[~es_test].copy(), datos.loc[es_test].copy()


def excluir_fallecimientos(datos):
    """Quita los encuentros que terminan en fallecimiento: no pueden readmitirse.

    Es una regla fija de la cohorte (como en Strack et al.), no un parámetro aprendido,
    así que se aplica igual a train y a test.
    """
    codigo = pd.to_numeric(datos["discharge_disposition_id"], errors="coerce")
    return datos.loc[~codigo.isin(CODIGOS_FALLECIMIENTO)].copy()


def _si_no(si, no):
    """Devuelve "Sí"/"No" y deja NaN donde ninguna condición se cumple."""
    return pd.Series(
        np.select([si.to_numpy(dtype=bool), no.to_numpy(dtype=bool)], ["Sí", "No"], default=""),
        index=si.index, dtype=object,
    ).replace("", np.nan)


def predictores_desde_encuentros(encuentros):
    """Prepara una partición de encuentros elegibles usando solo su historia anterior."""
    historial = limpiar_faltantes_eda(encuentros.loc[:, [*IDENTIFICADORES, "race"]], columnas=["race"])
    raza = imputar_moda_por_paciente(historial, "race", valor_desconocido=DESCONOCIDO)
    X = encuentros.drop(columns=[*IDENTIFICADORES, OBJETIVO], errors="ignore")
    X["race"] = raza["race_imputada"].reindex(X.index)
    return derivar_predictores_readmision(X)


def derivar_predictores_readmision(X):
    """Deriva los predictores de laboratorio y medicación a partir del registro original.

    - Conteos de tratamiento: se calculan con los cuatro estados de los 21 fármacos,
      antes de resumir los orales.
    - Laboratorio: `<prueba>_medido` (Sí/No) indica si se solicitó la prueba y el resultado
      queda solo para las mediciones; `None` pasa a NaN y se imputa en el pipeline.
    - Antidiabéticos orales: binario de administración (Sí si Steady/Up/Down, No si No).
      insulin conserva sus estados.
    """
    if any(f"{prueba}{SUFIJO_MEDIDO}" in X for prueba in PRUEBAS_LABORATORIO):
        raise ValueError("Los predictores ya están derivados; aplicá la función una sola vez.")
    medicamentos = X.loc[:, list(MEDICAMENTOS_ANTIDIABETICOS)]
    estados_validos = medicamentos.isin(("No", *ESTADOS_USO_MEDICAMENTO)).all(axis=1)
    conteos = {
        CONTEOS_TRATAMIENTO[0]: medicamentos.isin(ESTADOS_USO_MEDICAMENTO).sum(axis=1),
        CONTEOS_TRATAMIENTO[1]: medicamentos.eq("Up").sum(axis=1),
        CONTEOS_TRATAMIENTO[2]: medicamentos.eq("Down").sum(axis=1),
    }
    derivadas = {columna: valores.where(estados_validos) for columna, valores in conteos.items()}
    for prueba, orden in PRUEBAS_LABORATORIO.items():
        if prueba not in X:
            continue
        medida = X[prueba].isin(orden)
        derivadas[prueba] = X[prueba].where(medida)
        derivadas[f"{prueba}{SUFIJO_MEDIDO}"] = _si_no(medida, X[prueba].eq("None"))
    for medicamento in ANTIDIABETICOS_ORALES:
        estados = X[medicamento]
        derivadas[medicamento] = _si_no(estados.isin(ESTADOS_USO_MEDICAMENTO), estados.eq("No"))
    return X.assign(**derivadas)


def derivar_historial_estadia_readmision(X):
    """Cruza internaciones previas y duración observada mediante cortes fijos."""
    internaciones = pd.to_numeric(X["number_inpatient"], errors="coerce")
    internaciones = internaciones.where(np.isfinite(internaciones) & internaciones.eq(internaciones.round()))
    historial = internaciones.clip(upper=2).map({0: "0", 1: "1", 2: "2+"}).astype("string")
    duracion = pd.to_numeric(X["time_in_hospital"], errors="coerce")
    duracion = duracion.where(duracion.eq(duracion.round()))
    estadia = pd.cut(duracion, [0, 3, 7, 14], labels=["1–3 días", "4–7 días", "8–14 días"])
    return historial.str.cat(estadia.astype("string"), sep=" / ").fillna(DESCONOCIDO).rename(
        "historial_x_estadia"
    )


def derivar_familias_orales_readmision(X):
    """Identifica el uso registrado de cada familia, incluidos los productos combinados."""
    familias = {}
    for familia, principios_activos in FAMILIAS_ANTIDIABETICOS_ORALES.items():
        columnas = [
            medicamento for medicamento in MEDICAMENTOS_ANTIDIABETICOS
            if principios_activos.intersection(medicamento.split("-"))
        ]
        estados = X[columnas]
        # Acepta los estados originales o el binario de administración ya derivado.
        alguna_prescripcion = estados.isin((*ESTADOS_USO_MEDICAMENTO, "Sí")).any(axis=1)
        todos_no = estados.eq("No").fillna(False).all(axis=1)
        familias[f"uso_{familia}"] = np.select(
            [alguna_prescripcion.to_numpy(dtype=bool), todos_no.to_numpy(dtype=bool)],
            ["Sí", "No"], default=DESCONOCIDO,
        )
    return pd.DataFrame(familias, index=X.index)


def normalizar_predictores(X, *, reglas):
    """Aplica reglas del diccionario y tipos sin estimar parámetros."""
    prohibidas = X.columns.intersection([*IDENTIFICADORES, OBJETIVO])
    if len(prohibidas):
        raise ValueError(f"Separá identificadores y objetivo de X: {prohibidas.tolist()}")

    columnas = [columna for columna, regla in reglas.items() if regla.tratamiento != "excluir"]
    datos = limpiar_faltantes_eda(X.loc[:, columnas])
    for columna, valores in datos.items():
        regla = reglas[columna]
        if regla.tratamiento == "numerica" and regla.agrupacion is not None:
            raise ValueError(f"{columna}: agrupación no compatible con una numérica.")
        texto = texto_para_faltantes(valores)
        texto = texto.mask(texto.isin(regla.valores_faltantes))
        if regla.agrupacion in {"familias_icd9", "diagnosticos_icd9"}:
            texto = agrupar_familias_icd9(texto, etiqueta_faltante=pd.NA)
            if regla.agrupacion == "diagnosticos_icd9" and columna != "diag_1":
                posicion = COLUMNAS_DIAGNOSTICO.index(columna) + 1
                cantidad = pd.to_numeric(X["number_diagnoses"], errors="coerce")
                texto = texto.mask(texto.isna() & cantidad.lt(posicion), NO_APLICA)
        elif regla.agrupacion == "admision":
            texto = texto.map(MAPAS_ADMISION[columna]).astype("string")
        elif regla.agrupacion not in {None, "categorias_raras"}:
            raise ValueError(f"{columna}: agrupación desconocida.")
        if _ordinal_por_rango(regla):
            fuera_de_orden = texto.notna() & ~texto.isin(regla.orden)
            if fuera_de_orden.any():
                raise ValueError(
                    f"{columna}: valores fuera del orden {sorted(texto[fuera_de_orden].unique())}. "
                    "Aplicá derivar_predictores_readmision antes de normalizar."
                )
            rangos = {nivel: float(rango) for rango, nivel in enumerate(regla.orden)}
            datos[columna] = texto.map(rangos).astype(float)
        elif regla.tratamiento == "numerica":
            datos[columna] = pd.to_numeric(texto, errors="coerce").astype(float)
            if regla.imputacion is None and datos[columna].isna().any():
                raise ValueError(
                    f"{columna}: hay faltantes y la imputación está desactivada."
                )
        else:
            if regla.relleno is not None:
                texto = texto.fillna(regla.relleno)
            datos[columna] = texto.astype(object).where(texto.notna(), np.nan)

    return datos


def _ordinal_por_rango(regla):
    """Una ordinal imputada con la mediana se normaliza como rango numérico."""
    return regla.tratamiento == "ordinal" and regla.imputacion == "median"


def _log1p_conteos(valores):
    if (valores < 0).any().any():
        raise ValueError("La transformación log1p de conteos requiere valores no negativos.")
    return np.log1p(valores)


def _indicador_positivo(valores):
    return (valores > 0).astype(float).where(pd.notna(valores))


def _agrupar_desde_dos(valores):
    return valores.clip(upper=2)


def _indicador_nueve_o_mas(valores):
    return (valores >= 9).astype(float).where(pd.notna(valores))


TRANSFORMACIONES_NUMERICAS = {
    "log1p": _log1p_conteos,
    "indicador_positivo": _indicador_positivo,
    "agrupar_desde_dos": _agrupar_desde_dos,
    "indicador_nueve_o_mas": _indicador_nueve_o_mas,
}


def _crear_transformador(columna, regla):
    if regla.tratamiento == "binaria":
        # El orden explícito fija el significado de 0/1 para train y test.
        return OrdinalEncoder(categories=[list(regla.orden)])
    if regla.tratamiento == "numerica":
        pasos = []
        if regla.transformacion is not None:
            if regla.transformacion not in TRANSFORMACIONES_NUMERICAS:
                raise ValueError(f"{columna}: transformación desconocida {regla.transformacion!r}.")
            pasos.append(("transformacion", FunctionTransformer(
                TRANSFORMACIONES_NUMERICAS[regla.transformacion],
                feature_names_out="one-to-one",
            )))
        if regla.escalar is not False:
            pasos.append(("escalado", StandardScaler()))
        return Pipeline(pasos) if pasos else "passthrough"
    if regla.tratamiento == "one_hot":
        frecuencia = None if regla.agrupacion == "categorias_raras" else regla.frecuencia_minima
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=frecuencia
        )
    if regla.tratamiento == "ordinal":
        if not regla.orden or len(regla.orden) != len(set(regla.orden)):
            raise ValueError(f"{columna}: la regla ordinal requiere un orden sin duplicados.")
        if _ordinal_por_rango(regla):
            # normalizar_predictores ya entregó el rango imputado (0, 1, 2).
            return StandardScaler() if regla.escalar else "passthrough"
        ordinal = OrdinalEncoder(
            categories=[[*regla.orden, np.nan]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        if regla.escalar:
            return Pipeline([("ordinal", ordinal), ("escalado", StandardScaler())])
        return ordinal
    raise ValueError(f"{columna}: tratamiento desconocido {regla.tratamiento!r}.")


def _nombres_normalizados(transformador, _nombres_entrada):
    reglas = transformador.kw_args["reglas"]
    return [columna for columna, regla in reglas.items() if regla.tratamiento != "excluir"]


def _columna_si_presente(columna, X):
    return [columna] if columna in X.columns else []


def _contexto_mice(datos):
    columnas = [
        "age", *COLUMNAS_NUMERICAS, "admission_type_id", "admission_source_id",
        *COLUMNAS_DIAGNOSTICO, "race", "gender", "medical_specialty", "payer_code",
    ]
    contexto = datos.loc[:, [c for c in columnas if c in datos]].copy()
    if "age" in contexto:
        contexto["age"] = contexto["age"].map(dict(zip(ORDEN_EDAD, range(len(ORDEN_EDAD))))).astype(float)
    return contexto


def crear_preparacion_variables(
    reglas, *, umbral_simple=0.05, max_iter=10, random_state=42,
    excluir_categoricas_constantes=True,
):
    """Prepara las variables originales para la selección, antes de codificarlas."""
    reglas = dict(reglas)
    columnas_prohibidas = set(reglas) & {*IDENTIFICADORES, OBJETIVO}
    if columnas_prohibidas:
        raise ValueError(f"Las reglas solo aplican a predictores: {sorted(columnas_prohibidas)}")
    frecuencias = {
        columna: regla.frecuencia_minima
        for columna, regla in reglas.items()
        if regla.agrupacion == "categorias_raras" and regla.tratamiento == "one_hot"
    }
    if all(regla.tratamiento == "excluir" for regla in reglas.values()):
        raise ValueError("Definí al menos una regla para una variable que quieras usar.")

    pasos = [
        ("normalizacion", FunctionTransformer(
            normalizar_predictores,
            kw_args={"reglas": reglas},
            feature_names_out=_nombres_normalizados,
        )),
    ]
    if frecuencias:
        pasos.append(("categorias_raras", AgrupadorCategoriasRaras(frecuencias)))
    pasos.extend([
        ("filtro_constantes", FiltroCategoricasConstantes(excluir_categoricas_constantes)),
        ("imputacion", ImputadorMixto(
            {
                columna: regla.imputacion
                for columna, regla in reglas.items() if regla.tratamiento != "excluir"
            },
            umbral_simple=umbral_simple, max_iter=max_iter,
            random_state=random_state, contexto_mice=_contexto_mice,
        )),
    ])
    return Pipeline(pasos)


def crear_codificador(reglas):
    """Codifica y escala las variables solicitadas según sus reglas."""
    transformadores = [
        (
            f"var_{columna}", _crear_transformador(columna, regla),
            partial(_columna_si_presente, columna),
        )
        for columna, regla in reglas.items()
        if regla.tratamiento != "excluir"
    ]
    return ColumnTransformer(
        transformadores, sparse_threshold=1.0, verbose_feature_names_out=False
    )


def crear_preprocesador(
    reglas, *, umbral_simple=0.05, max_iter=10, random_state=42,
    excluir_categoricas_constantes=True,
):
    """Construye un pipeline completo sin ajustar."""
    preparacion = crear_preparacion_variables(
        reglas, umbral_simple=umbral_simple, max_iter=max_iter, random_state=random_state,
        excluir_categoricas_constantes=excluir_categoricas_constantes,
    )
    return Pipeline([*preparacion.steps, ("por_variable", crear_codificador(reglas))])


def indices_remuestreo_hibrido(y, *, proporcion_sobre=0.25, proporcion_final=0.50, semilla=42):
    """Devuelve posiciones de train tras replicar clase 1 y submuestrear clase 0."""
    y = np.asarray(y)
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("El remuestreo requiere un objetivo binario con ambas clases.")
    negativos = np.flatnonzero(y == 0)
    positivos = np.flatnonzero(y == 1)
    razon_original = len(positivos) / len(negativos)
    if not razon_original < proporcion_sobre < proporcion_final <= 1:
        raise ValueError("La razón original debe ser menor que las razones de sobre y submuestreo.")
    rng = np.random.default_rng(semilla)
    cantidad_positivos = int(proporcion_sobre * len(negativos))
    adicionales = rng.choice(positivos, cantidad_positivos - len(positivos), replace=True)
    conservados = rng.choice(negativos, int(cantidad_positivos / proporcion_final), replace=False)
    return rng.permutation(np.concatenate((positivos, adicionales, conservados)))
