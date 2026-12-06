# Diabetes Readmission Analysis

## Descripción del proyecto

Proyecto académico desarrollado en el marco de la materia **Análisis de Datos** de la Especialización en Inteligencia Artificial (CEIA) de la Facultad de Ingeniería de la Universidad de Buenos Aires (FIUBA).

El trabajo se basa en el análisis de registros clínicos de pacientes diagnosticados con diabetes hospitalizados en 130 hospitales y redes de atención de Estados Unidos entre 1999 y 2008.

El dataset contiene 101.766 registros y 50 columnas (47 variables, dos identificadores y la variable objetivo) que incluyen información demográfica, antecedentes clínicos, resultados de laboratorio, tratamientos farmacológicos y características de las hospitalizaciones.

El objetivo del proyecto es analizar los datos, preparar la información y construir matrices de entrenamiento y prueba para predecir la readmisión hospitalaria antes de los 30 días. Los notebooks preliminares describen el archivo completo. Las decisiones de preparación se toman con train después de separar a los pacientes.

## Dataset

**Nombre:** Diabetes 130-US Hospitals for Years 1999–2008

**Fuente:** UCI Machine Learning Repository

**Enlace:** https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals-for-years-1999-2008

### Características principales

| Característica           | Descripción                                                 |
| ------------------------ | ----------------------------------------------------------- |
| Cantidad de registros    | 101.766                                                     |
| Cantidad de columnas     | 50 (47 variables, 2 identificadores y la variable objetivo) |
| Período                  | 1999–2008                                                   |
| Instituciones            | 130 hospitales y redes de atención                          |
| Dominio                  | Salud / Medicina                                            |
| Tipos de variables       | Categóricas y numéricas                                     |
| Problema potencial de ML | Clasificación supervisada                                   |

Los registros corresponden a hospitalizaciones de pacientes diagnosticados con diabetes que permanecieron internados entre 1 y 14 días, durante las cuales se realizaron análisis de laboratorio y se administraron medicamentos.

La variable de interés es la readmisión hospitalaria, que contempla tres categorías: sin readmisión, readmisión antes de los 30 días y readmisión después de los 30 días del alta.

## Decisiones de preparación

### Partición, objetivo y cohorte

Cada fila representa una hospitalización. Para predecir la readmisión temprana, `readmitted = <30` se codifica como 1 y las etiquetas `>30` y `NO` como 0. Conservamos los encuentros repetidos de un paciente y los asignamos juntos a una partición. El notebook 1 usa el primer bloque de `StratifiedGroupKFold` con cinco bloques y semilla 42. La asignación se guarda en [pacientes_test.csv](dataset/pacientes_test.csv).

| Etapa                |  Train |   Test | Decisión                                                                                                                                                                |
| -------------------- | -----: | -----: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Partición inicial    | 81.413 | 20.353 | Ningún paciente aparece en ambos conjuntos. Los dos notebooks preliminares describen las 101.766 hospitalizaciones. Las decisiones de preparación se estudian en train. |
| Encuentros elegibles | 80.095 | 20.019 | Se excluyen los egresos por fallecimiento (códigos 11, 19, 20 y 21), porque la readmisión posterior al alta solo es posible para quien sobrevive.                       |
| Filas entregadas     | 53.304 | 20.019 | Se remuestrea train al final. Test conserva sus 2.334 positivos y sus 17.685 negativos elegibles.                                                                       |

### Tratamiento y codificación por variable

Al leer el CSV, `?` y los campos vacíos se interpretan como faltantes. También hay códigos de ausencia con significado propio. Las siguientes reglas se aplican antes de proyectar con PCA. [Análisis de faltantes y extremos](notebooks/3_datos_faltantes_outliers.ipynb) · [Decisiones por variable](notebooks/4_nuevas_features_y_agrupamiento.ipynb) · [Codificación](notebooks/5_codificacion_discretas.ipynb)

| Variable o grupo                              | Qué hicimos y por qué                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `patient_nbr`, `encounter_id`                 | El primero identifica al paciente para la partición y el segundo identifica el encuentro. Ambos se usan para consultar antecedentes y se guardan aparte como metadatos.                                                                                                                                                                                                                                                                                                                                                         |
| `weight`                                      | Excluimos el peso y su indicador de registro. Faltaba en el 96,90 % del train exploratorio y el hecho de tener peso registrado mostraba una asociación prácticamente nula con la readmisión.                                                                                                                                                                                                                                                                                                                                    |
| `race`, `gender`                              | Para `race` recuperamos la moda única de los valores registrados en encuentros elegibles previos del mismo paciente. El orden por `encounter_id` aproxima la cronología, ya que faltan fechas. Ante empate o sin antecedentes usamos `Desconocido`. Se recuperaron 24 registros en train y 10 en test. En `gender` sustituimos `Unknown/Invalid` por la moda de train (`Female`), en dos encuentros de train y uno de test. Ambas sirven como auxiliares de MICE. Solo `race` pasó la selección final.                          |
| `medical_specialty`, `payer_code`             | Primero agrupamos en `Otros` las categorías con frecuencia inferior al 0,5 % entre los valores **observados** de train. Después imputamos los faltantes con MICE categórico. Cada variable se estima usando la otra y el contexto demográfico, clínico y administrativo del encuentro. Elegimos este tratamiento porque la ausencia varía con el contexto de registro. Usamos una cadena de tres iteraciones con semilla 42 y reutilizamos en test los grupos y modelos aprendidos en train. Ambas variables pasaron a one-hot. |
| Tipo y origen del ingreso, destino al alta    | En `admission_type_id` los códigos 5, 6 y 8 pasan a `Desconocido`. En `admission_source_id` se hace lo mismo con 9, 15, 17, 20 y 21, y en `discharge_disposition_id` con 18, 25 y 26. Conservamos como categoría la ausencia de información. Agrupamos orígenes y destinos con significado equivalente y codificamos las tres variables con one-hot.                                                                                                                                                                            |
| `diag_1`, `diag_2`, `diag_3`                  | Agrupamos los códigos ICD-9 registrados en nueve familias clínicas y conservamos la posición del diagnóstico. Si falta un diagnóstico secundario y la cantidad registrada es menor que su posición, asignamos `No aplica`. Los demás faltantes quedan como `Desconocido`. Usamos el conteo original antes de discretizarlo y aplicamos one-hot por posición.                                                                                                                                                                    |
| `age`, `A1Cresult`, `max_glu_serum`           | La edad conserva el orden de sus décadas. En laboratorio, `None` indica que no hay resultado registrado. Cada prueba aporta un indicador `_medido` y un resultado ordinal. Los niveles son `Norm`, `>7`, `>8` para HbA1c y `Norm`, `>200`, `>300` para glucemia. Si falta el resultado, usamos la mediana del rango medido en train (1 en ambas pruebas). El indicador permite distinguir esa imputación de una medición real. La codificación one-hot de todos los resultados con un nivel «no medido» quedó como alternativa. |
| Antidiabéticos orales, `insulin`, `change`    | Para cada uno de los 20 productos orales variables, `Steady`, `Up` y `Down` indican administración. Solo el 8,6 % de los usos registró un cambio de dosis. Conservar los cuatro estados por oral quedó como alternativa. En insulina hubo cambios en el 43,4 % de los usos, por lo que conservamos sus cuatro estados. También conservamos `change`, el indicador de cambio del tratamiento.                                                                                                                                    |
| Conteos del tratamiento y exclusiones         | Antes de resumir los estados de los productos, contamos los antidiabéticos administrados (`num_diabetes_medications`), con aumento (`num_medications_up`) y con reducción de dosis (`num_medications_down`). Los tres pasaron la selección. Excluimos `diabetesMed` porque coincide con haber recibido algún antidiabético, y `examide` y `citoglipton` porque fueron constantes en train.                                                                                                                                      |
| Utilización previa y cantidad de diagnósticos | En la entrega usamos `0 / 1+` para `number_outpatient`, `0 / 1 / 2+` para `number_emergency` y `number_inpatient`, y `1–8 / 9+` para `number_diagnoses`. Codificamos los intervalos según su orden. Conservamos los encuentros con valores extremos válidos.                                                                                                                                                                                                                                                                    |
| Duración, procedimientos y medicación total   | `time_in_hospital`, `num_lab_procedures`, `num_procedures` y `num_medications` mantienen sus valores numéricos. La última cuenta la medicación general del encuentro. Estas columnas llegaron completas al imputador y se estandarizaron con la media y el desvío de train.                                                                                                                                                                                                                                                     |

### Selección, PCA y remuestreo

1. **Selección.** Después de agrupar e imputar, evaluamos 48 variables candidatas del train elegible, con los conteos en su escala original y antes de expandir las categorías. Pasaron las 36 con información mutua ajustada por azar (AMI) positiva con la readmisión. El control de redundancia entre predictores, con umbral de 0,90, no produjo exclusiones adicionales. Los contrastes estadísticos sobre un encuentro por paciente se usaron para interpretar las asociaciones.
2. **Codificación.** En el notebook 5 hay 24 candidatas binarias: 20 productos orales, dos indicadores de medición, `change` y `gender`. Tras seleccionar en train quedan 12. Cada una aporta una columna 0/1 sin escalar, con 1 para uso, medición registrada o cambio. Las nominales multiclase, incluida `insulin`, conservan el one-hot completo. Los nueve productos orales seleccionados fueron `metformin`, `repaglinide`, `glimepiride`, `glyburide-metformin`, `rosiglitazone`, `glyburide`, `pioglitazone`, `tolazamide` y `chlorpropamide`. Estandarizamos los conteos y los rangos ordinales con parámetros de train. La matriz resultante tiene 134 predictores.
3. **PCA.** Ajustamos los ejes sobre train antes de remuestrear y proyectamos test con esos mismos ejes. Conservamos el mínimo de componentes que alcanza el 90 % de la varianza. Con los cuatro conteos discretizados, 37 componentes explican el 90,203 %. Guardamos también la matriz sin PCA para conservar la interpretación por variable.
4. **Desbalance.** Con semilla 42, replicamos positivos hasta una razón positivos/negativos de 0,25 y luego submuestreamos negativos sin reemplazo hasta una razón de 0,50. Así pasamos de 9.023 positivos en 80.095 encuentros elegibles de train (11,27 %) a 17.768 positivos y 35.536 negativos (33,33 % de positivos). Las versiones con y sin PCA comparten filas, etiquetas y orden.

Las internaciones previas tuvieron la mayor AMI con la readmisión, seguidas de las urgencias previas y el destino al alta. En el notebook 6 bis, HDBSCAN identificó 19 grupos en el mapa UMAP de train. Esos perfiles describen combinaciones de variables. Por ejemplo, en G19 el 99,9 % de los encuentros registró dos o más urgencias previas y la readmisión del grupo fue del 18,60 %, frente al 11,27 % de todo el train elegible. La pertenencia al grupo se usó solo para el análisis exploratorio. [Selección de variables](notebooks/6_preprocesamiento_train_test.ipynb) · [Perfiles de los grupos](notebooks/6.bis_visualizacion_asociaciones.ipynb)

### Por qué la entrega usa esta representación

Las comparaciones se hicieron en train, manteniendo fija la imputación MICE. La AMI mide asociación con la etiqueta y el error de reconstrucción mide qué información conserva el PCA. Para comparar clasificadores, la validación deberá separar pacientes y volver a ajustar la preparación y el remuestreo dentro del entrenamiento de cada partición. Test queda reservado para la evaluación final. [Comparaciones y tablas finales](notebooks/7_variantes_y_entrega.ipynb)

| Variante evaluada                                   | Evidencia y decisión                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Productos individuales o familias farmacológicas    | Las cuatro familias redujeron el bloque de 9 a 4 columnas y el PCA de 37 a 36 componentes. La AMI del perfil oral pasó de 0,000262 a 0,000321. Conservamos los productos porque permiten identificar qué fármaco se administró. Las familias quedan como opción más compacta.                                                                                                                                                                              |
| Internaciones previas × duración de la estancia     | La relación entre la duración y la readmisión varió con el historial de ingresos. El cruce añadió nueve columnas y su AMI fue 0,0095 frente a 0,0164 para las internaciones previas solas en el análisis del notebook 4. En la entrega conservamos ambas variables por separado. El aporte predictivo adicional del cruce queda abierto.                                                                                                                   |
| Transformación logarítmica de la utilización previa | `log1p` redujo el error medio al reconstruir los tres conteos en sus unidades originales, pero lo aumentó en el 1 % de encuentros con mayor utilización. Volvió a requerir 37 componentes. Quedó como alternativa para clasificación.                                                                                                                                                                                                                      |
| Conteos originales o discretizados                  | En train exploratorio, la readmisión con una consulta ambulatoria (14,00 %) fue similar a la de dos o más (13,61 %). Para internaciones previas, pasó de 12,70 % con una a 21,78 % con dos o más. Los cortes elegidos conservan esas diferencias y simplifican la lectura. Frente a los conteos originales, se mantuvieron las 37 componentes y la variación sin reconstruir en positivos pasó del 8,72 % al 9,29 %, medida en el espacio de cada versión. |

### Archivos de entrega

El notebook 7 escribe seis tablas, cada una en CSV y Parquet. `train_sin_pca` y `test_sin_pca` contienen 134 predictores, y `train_con_pca` y `test_con_pca` contienen 37 componentes. Las cuatro incluyen además la etiqueta binaria `readmitted`. `metadatos_train` y `metadatos_test` permiten recuperar el paciente y el encuentro de cada fila, incluidas las repeticiones del remuestreo. [Tablas preparadas](dataset/preparados/)

## Estructura del repositorio

El notebook 0 presenta el contexto y el estudio original. El recorrido de preparación comienza en el notebook 1 y termina con la exportación del notebook 7. [Contexto del dataset](notebooks/0_contexto_dataset.ipynb)

1. [Variables y partición](notebooks/1_variables_analisis.ipynb). Partición por paciente, diccionario, tipos, distribuciones y propuestas de representación.
2. [Correlaciones y asociaciones](notebooks/2_variables_correlaciones.ipynb). Asociaciones entre variables y con la readmisión.
3. [Faltantes y extremos](notebooks/3_datos_faltantes_outliers.ipynb). Mecanismos de ausencia, pruebas de laboratorio no solicitadas y valores extremos.
4. [Variables derivadas y decisiones por variable](notebooks/4_nuevas_features_y_agrupamiento.ipynb). Faltantes, familias de diagnósticos, medicación, conteos de utilización, alta e ingreso.
5. [Codificación de discretas](notebooks/5_codificacion_discretas.ipynb). Imputación MICE de especialidad y financiador, codificación de variables discretas y tratamiento de las pruebas de laboratorio.
6. [Selección, codificación, PCA y remuestreo](notebooks/6_preprocesamiento_train_test.ipynb). Matriz de referencia y verificación de train y test.
   - [6 bis. PCA, t-SNE y UMAP](notebooks/6.bis_visualizacion_asociaciones.ipynb). Biplot de PCA y comparación antes y después del preprocesamiento sobre los 80.095 encuentros elegibles de train. El gráfico final muestra los perfiles de los 19 grupos del UMAP preparado.
7. [Variantes y entrega final](notebooks/7_variantes_y_entrega.ipynb). Comparación de representaciones y matrices finales con los conteos discretizados, con y sin PCA.

Otros archivos:

- [Exploración inicial](notebooks/exploracion_inicial.ipynb) y [primeros diagramas](notebooks/primeros_diagramas_de_EDA.ipynb). Descripción del CSV completo antes de la partición por paciente del notebook 1. Incluye controles de estructura, faltantes, duplicados y gráficos univariados. Las decisiones de preparación y remuestreo se toman con train en el recorrido principal.
- `helpers/`. Funciones compartidas por los notebooks (preprocesamiento, selección de variables, visualización y la referencia que reutiliza el notebook 7).
- [Dataset](dataset). CSV original, diccionario administrativo y asignación de pacientes reservados para test.
- `dataset/preparados/`. Tablas de train y test con y sin PCA, y metadatos de paciente y encuentro. Se generan en formatos Parquet y CSV al ejecutar la última celda del notebook 7.

## Tecnologías y herramientas

El proyecto se desarrolla utilizando Python y Jupyter Notebook.

Principales librerías previstas:

- **NumPy:** operaciones numéricas y procesamiento de datos.
- **Pandas:** manipulación y análisis de datos.
- **Matplotlib:** generación de visualizaciones.
- **Seaborn:** visualización y análisis estadístico.
- **Missingno:** exploración y visualización de valores faltantes.
- **SciPy:** herramientas de análisis científico y estadístico.
- **Scikit-learn:** codificación, PCA y utilidades de aprendizaje automático.
- **miceforest:** imputación categórica encadenada (MICE) en la preparación compartida de los notebooks 5 y 6.

Las dependencias y sus versiones se encuentran especificadas en `requirements.txt`.

## Configuración del entorno

Para reproducir el entorno de trabajo, se recomienda utilizar Python 3.11.

1. Clonar el repositorio:

```bash
git clone <URL_DEL_REPOSITORIO>
```

2. Ingresar al directorio del proyecto:

```bash
cd Actividad-Grupal-AndD
```

3. Crear y activar un entorno virtual:

**macOS y Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

4. Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

5. Seleccionar el entorno virtual como intérprete de Python y kernel de Jupyter en VS Code.

## Objetivos del análisis

- Describir el archivo de origen y separar los pacientes antes del análisis que orienta el modelado.
- Explorar distribuciones y asociaciones, e identificar valores faltantes, anomalías y outliers.
- Decidir representaciones por variable y justificarlas con train.
- Construir matrices preparadas (con y sin PCA, con remuestreo de train) sin filtrar información de test.

## Estado del proyecto

Las matrices de entrenamiento y prueba están preparadas. La comparación de clasificadores y su evaluación en pacientes nuevos corresponden a una etapa posterior.

---

**Proyecto académico – CEIA | FIUBA**
