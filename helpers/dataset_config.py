import pandas as pd
from pathlib import Path


def load_expected_categories(ordinal_categories):

    # Cargar el diccionario de códigos administrativos
    dataset_dir = Path(__file__).resolve().parent.parent / "dataset"

    df_IDS_mapping = pd.read_csv(
        dataset_dir / "IDS_mapping.csv",
        keep_default_na=False
    )

    # Variables administrativas
    administrative_variables = [
        'admission_type_id',
        'discharge_disposition_id',
        'admission_source_id'
    ]

    # Diccionario de códigos y descripciones
    administrative_categories = {
        variable: {}
        for variable in administrative_variables
    }

    current_variable = administrative_variables[0]

    for code, description in df_IDS_mapping.itertuples(
        index=False, name=None
    ):
        code = str(code).strip()

        if code in administrative_variables:
            current_variable = code

        elif code.isdigit():
            administrative_categories[current_variable][int(code)] = (
                description.strip()
            )

    # Variables asociadas a medicamentos para la diabetes
    medication_variables = [
        'metformin', 'repaglinide', 'nateglinide',
        'chlorpropamide', 'glimepiride', 'acetohexamide',
        'glipizide', 'glyburide', 'tolbutamide',
        'pioglitazone', 'rosiglitazone', 'acarbose',
        'miglitol', 'troglitazone', 'tolazamide',
        'examide', 'citoglipton', 'insulin',
        'glyburide-metformin', 'glipizide-metformin',
        'glimepiride-pioglitazone', 'metformin-rosiglitazone',
        'metformin-pioglitazone'
    ]

    # Categorías esperadas según el diccionario de variables
    expected_categories = {
        **ordinal_categories,

        'race': ['Caucasian', 'Asian', 'AfricanAmerican', 'Hispanic', 'Other'],
        'gender': ['Male', 'Female', 'Unknown/Invalid'],
        'max_glu_serum': ['None', 'Norm', '>200', '>300'],
        'A1Cresult': ['None', 'Norm', '>7', '>8'],
        'change': ['No', 'Ch'],
        'diabetesMed': ['No', 'Yes'],
        'readmitted': ['NO', '>30', '<30']
    }

    # Incorporar las categorías de los medicamentos
    expected_categories.update({
        variable: ['No', 'Steady', 'Up', 'Down']
        for variable in medication_variables
    })

    # Incorporar las categorías administrativas
    expected_categories.update({
        variable: sorted(categories.keys())
        for variable, categories in administrative_categories.items()
    })

    return (
        administrative_variables,
        administrative_categories,
        medication_variables,
        expected_categories
    )