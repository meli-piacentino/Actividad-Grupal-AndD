"""Imputación simple, iterativa numérica y MICE categórica ajustadas en train."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.utils.validation import check_is_fitted


class ImputadorMixto(TransformerMixin, BaseEstimator):
    """Imputación simple, iterativa numérica y MICE categórica ajustadas en train."""
    def __init__(
        self, estrategias, *, umbral_simple=0.05, max_iter=10, random_state=42, contexto_mice=None,
    ):
        self.estrategias = estrategias
        self.umbral_simple = umbral_simple
        self.max_iter = max_iter
        self.random_state = random_state
        self.contexto_mice = contexto_mice

    def _entradas_mice(self, datos):
        contexto = self.contexto_mice(datos) if self.contexto_mice is not None else datos
        return contexto.reset_index(drop=True)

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
            if metodo not in (None, "iterative", "mice"):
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
            if faltantes[c] == 1 and metodo in {"iterative", "median", "most_frequent", "mice"}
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
        self.columnas_mice_ = [c for c, metodo in metodos.items() if metodo == "mice"]
        if self.columnas_mice_:
            from miceforest import ImputationKernel

            contexto = self._entradas_mice(datos)
            categoricas = contexto.select_dtypes(exclude="number").columns
            # Las auxiliares categóricas con faltantes usan la moda del ajuste.
            auxiliares = categoricas.difference(self.columnas_mice_)
            self.modas_contexto_ = {
                c: contexto[c].mode().iat[0] for c in auxiliares if contexto[c].notna().any()
            }
            contexto = contexto.fillna(self.modas_contexto_).astype(dict.fromkeys(categoricas, "category"))
            self.tipos_mice_ = contexto.dtypes
            self.kernel_mice_ = ImputationKernel(
                contexto, variable_schema=self.columnas_mice_,
                mean_match_strategy="fast", random_state=self.random_state,
            )
            self.kernel_mice_.mice(
                3, num_iterations=40, num_threads=2, deterministic=True, force_col_wise=True, verbosity=-1,
            )
        return self

    def transform(self, X):
        check_is_fitted(self, "iterativo_")
        datos = self.simples_.transform(X).loc[:, self.feature_names_in_]
        if self.iterativo_ is not None and datos[self.columnas_iterativas_].isna().any().any():
            imputados = self.iterativo_.transform(datos.loc[:, self.numericas_])
            posiciones = self.numericas_.get_indexer(self.columnas_iterativas_)
            datos[self.columnas_iterativas_] = imputados[:, posiciones]
        if self.columnas_mice_ and datos[self.columnas_mice_].isna().any().any():
            contexto = self._entradas_mice(datos).fillna(self.modas_contexto_).astype(self.tipos_mice_)
            completados = self.kernel_mice_.impute_new_data(
                contexto, random_state=self.random_state,
            ).complete_data()
            for columna in self.columnas_mice_:
                ausentes = datos[columna].isna()
                datos.loc[ausentes, columna] = completados.loc[ausentes.to_numpy(), columna].to_numpy()
        return datos

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()
