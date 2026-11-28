# Diabetes Readmission Analysis

## Descripción del proyecto

Proyecto académico desarrollado en el marco de la materia **Análisis de Datos** de la Especialización en Inteligencia Artificial (CEIA) de la Facultad de Ingeniería de la Universidad de Buenos Aires (FIUBA).

El trabajo se basa en el análisis de registros clínicos de pacientes diagnosticados con diabetes hospitalizados en 130 hospitales y redes de atención de Estados Unidos entre 1999 y 2008.

El dataset contiene 101.766 registros y 50 columnas (47 variables, dos identificadores y la variable objetivo) que incluyen información demográfica, antecedentes clínicos, resultados de laboratorio, tratamientos farmacológicos y características de las hospitalizaciones.

El objetivo del proyecto es analizar los datos, preparar la información y construir matrices de entrenamiento y prueba para predecir la readmisión hospitalaria antes de los 30 días. El análisis exploratorio, la selección de variables, la codificación y el remuestreo se ajustan solo con train, sobre una partición por paciente.

## Dataset

**Nombre:** Diabetes 130-US Hospitals for Years 1999–2008

**Fuente:** UCI Machine Learning Repository

**Enlace:** https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals-for-years-1999-2008

### Características principales

| Característica | Descripción |
|---|---|
| Cantidad de registros | 101.766 |
| Cantidad de columnas | 50 (47 variables, 2 identificadores y la variable objetivo) |
| Período | 1999–2008 |
| Instituciones | 130 hospitales y redes de atención |
| Dominio | Salud / Medicina |
| Tipos de variables | Categóricas y numéricas |
| Problema potencial de ML | Clasificación supervisada |

Los registros corresponden a hospitalizaciones de pacientes diagnosticados con diabetes que permanecieron internados entre 1 y 14 días, durante las cuales se realizaron análisis de laboratorio y se administraron medicamentos.

La variable de interés es la readmisión hospitalaria, que contempla tres categorías: sin readmisión, readmisión antes de los 30 días y readmisión después de los 30 días del alta.

## Estructura del repositorio

Los notebooks se leen en orden. El primero reserva el 20 % de los pacientes para test y todos los análisis posteriores usan solo train.

1. [Variables y partición](notebooks/1_variables_analisis.ipynb). Partición por paciente, diccionario, tipos, distribuciones y propuestas de representación.
2. [Correlaciones y asociaciones](notebooks/2_variables_correlaciones.ipynb). Asociaciones entre variables y con la readmisión.
3. [Faltantes y extremos](notebooks/3_datos_faltantes_outliers.ipynb). Mecanismos de ausencia, pruebas de laboratorio no solicitadas y valores extremos.
4. [Variables derivadas y decisiones por variable](notebooks/4_nuevas_features_y_agrupamiento.ipynb). Faltantes, familias de diagnósticos, medicación, conteos de utilización, alta e ingreso.
5. [Codificación de discretas](notebooks/5_codificacion_discretas.ipynb). Reglas de las variables discretas y de las pruebas de laboratorio.
6. [Selección, codificación, PCA y remuestreo](notebooks/6_preprocesamiento_train_test.ipynb). Matriz de referencia y verificación de train y test.
7. [Variantes y entrega final](notebooks/7_variantes_y_entrega.ipynb). Comparación de representaciones, imputación con MICE y matrices finales con y sin PCA.

Otros archivos:

- [Exploración inicial](notebooks/exploracion_inicial.ipynb) y [primeros diagramas](notebooks/primeros_diagramas_de_EDA.ipynb). Notebooks de exploración inicial que no forman parte del recorrido principal.
- `helpers/`. Funciones compartidas por los notebooks (preprocesamiento, selección de variables, visualización y la referencia que reutiliza el notebook 7).
- [Dataset](dataset). CSV original, diccionario administrativo y asignación de pacientes reservados para test.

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
- **miceforest:** imputación categórica encadenada (MICE) del notebook 7.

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

- Caracterizar el dataset y separar una partición de test por paciente antes de explorar.
- Explorar distribuciones y asociaciones, e identificar valores faltantes, anomalías y outliers.
- Decidir representaciones por variable y justificarlas con train.
- Construir matrices preparadas (con y sin PCA, con remuestreo de train) sin filtrar información de test.

## Estado del proyecto

En desarrollo.

---

**Proyecto académico – CEIA | FIUBA**
