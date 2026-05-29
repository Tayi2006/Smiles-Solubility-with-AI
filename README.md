# SMILES-Based Aqueous Solubility Prediction

Este proyecto desarrolla un MVP de química computacional para la predicción de solubilidad acuosa de compuestos químicos utilizando representaciones moleculares en formato SMILES y modelos de aprendizaje automático.

La propuesta parte de la idea de que la estructura molecular puede transformarse en información numérica mediante herramientas como RDKit. A partir de cada molécula se extraen descriptores químicos y fingerprints moleculares, los cuales son utilizados para entrenar modelos predictivos capaces de estimar la solubilidad acuosa de nuevos compuestos.

El proyecto se enfoca únicamente en solubilidad, ya que esta propiedad está fuertemente relacionada con características estructurales como polaridad, peso molecular, LogP, área polar superficial y capacidad de formar puentes de hidrógeno. Esto permite construir un flujo de trabajo más claro, manejable y químicamente interpretable.

## Objetivo

Evaluar si las representaciones SMILES y los descriptores moleculares derivados de ellas pueden utilizarse para predecir tendencias de solubilidad acuosa mediante modelos de aprendizaje automático.

## Enfoque del MVP

El flujo general del proyecto es:

SMILES → Molécula procesada con RDKit → Descriptores químicos → Modelo predictivo → Predicción de solubilidad

## Tecnologías principales
- Python
- RDKit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / seaborn
- Jupyter Notebook

## Modelos Planteados

- Regresión Lineal
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Support Vector Regression
- K-Nearest Neighbors Regressor
- MLP Regressor

## Valor del proyecto

Este proyecto no busca reemplazar la validación experimental de laboratorio. Su propósito es explorar cómo los modelos computacionales pueden servir como una herramienta preliminar para analizar moléculas, detectar patrones estructurales y apoyar la toma de decisiones en etapas iniciales de investigación química.
