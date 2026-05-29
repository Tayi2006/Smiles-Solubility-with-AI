# SMILES-Based Aqueous Solubility Prediction

Este proyecto desarrolla un MVP de química computacional para la predicción de solubilidad acuosa de compuestos químicos utilizando representaciones moleculares en formato SMILES y modelos de aprendizaje automático.

La propuesta parte de la idea de que la estructura molecular puede transformarse en información numérica mediante herramientas como RDKit. A partir de cada molécula se extraen descriptores químicos y fingerprints moleculares, los cuales son utilizados para entrenar modelos predictivos capaces de estimar la solubilidad acuosa de nuevos compuestos.

El proyecto se enfoca únicamente en solubilidad, ya que esta propiedad está fuertemente relacionada con características estructurales como polaridad, peso molecular, LogP, área polar superficial y capacidad de formar puentes de hidrógeno. Esto permite construir un flujo de trabajo más claro, manejable y químicamente interpretable.

## Objetivo

Evaluar si las representaciones SMILES y los descriptores moleculares derivados de ellas pueden utilizarse para predecir tendencias de solubilidad acuosa mediante modelos de aprendizaje automático.

## Enfoque del MVP

El flujo general del proyecto es:

```text
SMILES → molécula procesada con RDKit → descriptores químicos → modelo predictivo → predicción de solubilidad
