# Diabetes Readmission Analysis

## Descripción del proyecto

Proyecto académico desarrollado en el marco de la materia **Análisis de Datos** de la Especialización en Inteligencia Artificial (CEIA) de la Facultad de Ingeniería de la Universidad de Buenos Aires (FIUBA).

El trabajo se basa en el análisis de registros clínicos de pacientes diagnosticados con diabetes hospitalizados en 130 hospitales y redes de atención de Estados Unidos entre 1999 y 2008.

El dataset contiene 101.766 registros y 47 variables que incluyen información demográfica, antecedentes clínicos, resultados de laboratorio, tratamientos farmacológicos y características de las hospitalizaciones.

El objetivo del proyecto es realizar un análisis exploratorio de los datos (EDA), identificar patrones y distribuciones, evaluar la calidad de la información y aplicar técnicas de visualización.

## Dataset

**Nombre:** Diabetes 130-US Hospitals for Years 1999–2008

**Fuente:** UCI Machine Learning Repository

**Enlace:** https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals-for-years-1999-2008

### Características principales

| Característica | Descripción |
|---|---|
| Cantidad de registros | 101.766 |
| Cantidad de variables | 47 |
| Período | 1999–2008 |
| Instituciones | 130 hospitales y redes de atención |
| Dominio | Salud / Medicina |
| Tipos de variables | Categóricas y numéricas |
| Problema potencial de ML | Clasificación supervisada |

Los registros corresponden a hospitalizaciones de pacientes diagnosticados con diabetes que permanecieron internados entre 1 y 14 días, durante las cuales se realizaron análisis de laboratorio y se administraron medicamentos.

La variable de interés es la readmisión hospitalaria, que contempla tres categorías: sin readmisión, readmisión antes de los 30 días y readmisión después de los 30 días del alta.

## Estructura del repositorio

- [Notebook 1](notebooks/1_variables_analisis.ipynb). Revisar cuántas hospitalizaciones aporta cada paciente, cargar la partición de referencia y explorar las variables de train.
- [Codificación](notebooks/5_codificacion_discretas.ipynb). Consultar las reglas de las variables discretas.
- [Preprocesamiento](notebooks/6_preprocesamiento_train_test.ipynb). Consultar las imputaciones, las variables seleccionadas y los datasets preparados con y sin PCA.
- [Dataset](dataset). Consultar el CSV original, su diccionario administrativo y la asignación de pacientes reservados para test.

## Tecnologías y herramientas

El proyecto se desarrolla utilizando Python y Jupyter Notebook.

Principales librerías previstas:

- **NumPy:** operaciones numéricas y procesamiento de datos.
- **Pandas:** manipulación y análisis de datos.
- **Matplotlib:** generación de visualizaciones.
- **Seaborn:** visualización y análisis estadístico.
- **Missingno:** exploración y visualización de valores faltantes.
- **SciPy:** herramientas de análisis científico y estadístico.
- **Scikit-learn:** aplicación de técnicas de aprendizaje automático.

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

- Caracterizar el dataset mediante el análisis de sus dimensiones, variables y tipos de datos.
- Explorar distribuciones, patrones y relaciones entre variables.
- Identificar valores faltantes, anomalías, inconsistencias y posibles outliers.
- Aplicar técnicas de visualización e interpretar los resultados.

## Estado del proyecto

En desarrollo.

---

**Proyecto académico – CEIA | FIUBA**
