"""Combina SimpleImputer e IterativeImputer en un paso ajustable por fold."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.utils.validation import check_is_fitted


class ImputadorMixto(TransformerMixin, BaseEstimator):
    """Combina SimpleImputer e IterativeImputer en un paso ajustable por fold."""
    def __init__(
        self, estrategias, *, umbral_simple=0.05, max_iter=10, random_state=42,
    ):
        self.estrategias = estrategias
        self.umbral_simple = umbral_simple
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        if not 0 <= self.umbral_simple <= 1:
            raise ValueError("umbral_simple debe ser una proporción entre 0 y 1.")
        faltantes = X.isna().mean()
        numericas = X.select_dtypes(include=["number", "bool"]).columns
        metodos, simples = {}, []
        for columna in X:
            simple = "median" if columna in numericas else "most_frequent"
            metodo = self.estrategias[columna]
            if metodo == "auto":
                metodo = "iterative" if faltantes[columna] > self.umbral_simple else simple
            if metodo not in (None, "iterative"):
                relleno = 0 if columna in numericas else "Sin datos"
                simples.append((f"imputar_{columna}", SimpleImputer(
                    strategy=metodo, fill_value=relleno, keep_empty_features=True,
                ), [columna]))
            metodos[columna] = metodo or "Sin imputar"

        columnas_iterativas = [c for c, metodo in metodos.items() if metodo == "iterative"]
        sin_codificar = X.columns.intersection(columnas_iterativas).difference(numericas)
        if len(sin_codificar):
            raise ValueError(
                "IterativeImputer requiere codificación numérica previa (notebook 5). "
                f"Columnas sin codificar: {', '.join(sin_codificar)}."
            )
        sin_observaciones = [
            c for c, metodo in metodos.items()
            if faltantes[c] == 1 and metodo in {"iterative", "median", "most_frequent"}
        ]
        if sin_observaciones:
            raise ValueError(f"Columnas sin valores observados en ajuste: {sin_observaciones}.")

        self.feature_names_in_ = X.columns.to_numpy()
        self.columnas_iterativas_ = columnas_iterativas
        self.resumen_ = pd.DataFrame({
            "Faltantes en ajuste (%)": 100 * faltantes, "Método de imputación": pd.Series(metodos),
        })
        self.simples_ = ColumnTransformer(
            simples, remainder="passthrough", verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        datos = self.simples_.fit_transform(X)
        self.iterativo_ = None
        if columnas_iterativas:
            self.numericas_ = numericas[datos.loc[:, numericas].notna().any()]
            if len(self.numericas_) < 2 or self.max_iter < 1:
                raise ValueError(
                    "IterativeImputer requiere al menos dos columnas numéricas con valores "
                    "observados y una iteración."
                )
            self.iterativo_ = IterativeImputer(
                max_iter=self.max_iter, random_state=self.random_state,
            ).fit(datos.loc[:, self.numericas_])
        return self

    def transform(self, X):
        check_is_fitted(self, "iterativo_")
        datos = self.simples_.transform(X).loc[:, self.feature_names_in_]
        if self.iterativo_ is None or not datos[self.columnas_iterativas_].isna().any().any():
            return datos
        imputados = self.iterativo_.transform(datos.loc[:, self.numericas_])
        posiciones = self.numericas_.get_indexer(self.columnas_iterativas_)
        datos[self.columnas_iterativas_] = imputados[:, posiciones]
        return datos

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()
