# MLP para predecir precios de casas

## Objetivo

El modelo recibe las características de una vivienda en Ames, Iowa, y estima su precio de venta en dólares (`SalePrice`). Es un problema de **regresión supervisada**. Durante el entrenamiento, la red aprende a partir de viviendas de `train.csv` cuyo precio de venta se conoce.

Elegimos Ames Housing porque combina características numéricas, como el área habitable, con categorías, como el vecindario. Permite practicar la preparación de datos tabulares y evaluar si una red densa aprende relaciones entre esas características y el precio. El conjunto etiquetado contiene 1,460 viviendas. [Datos de Ames Housing en Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

## Entrada del modelo

Cada vivienda se representa como un vector numérico. Se excluyen `SalePrice`, que es el objetivo, e `Id`, que identifica el registro. Se imputan los valores faltantes según el significado de cada columna, se estandarizan las variables numéricas y se aplica codificación *one-hot* a las variables categóricas. Por ejemplo, `Neighborhood` se convierte en indicadores de vecindario.

El preprocesamiento se ajusta con el conjunto de entrenamiento y se reutiliza en validación y prueba. El número de características resultantes, `n_features`, determina el tamaño de la entrada del MLP.

## Arquitectura propuesta

```text
Características de la vivienda (n_features)
    → Capa densa (64 neuronas) + ReLU
    → Capa densa (32 neuronas) + ReLU
    → Capa densa (1 neurona)
    → Predicción en escala logarítmica
    → expm1 → Precio de venta estimado (USD)
```

| Capa | Qué hace |
| --- | --- |
| Densa de 64 neuronas + ReLU | Cada neurona combina las características de entrada con pesos aprendidos y aplica ReLU. Esto permite aprender relaciones no lineales, por ejemplo, que el efecto de aumentar la superficie pueda variar según la calidad de la vivienda. |
| Densa de 32 neuronas + ReLU | Combina las 64 activaciones anteriores en 32 características aprendidas que la red puede usar para estimar el precio. |
| Densa de 1 neurona | Combina las 32 activaciones en un único valor por vivienda. La salida lineal estima `log1p(SalePrice)`. |

Con las 310 características resultantes del preprocesamiento, la red tiene **22,017 parámetros entrenables**, incluidos los pesos y sesgos de sus tres capas densas.

## Transformación del precio

Para entrenar el modelo, usamos `log1p(SalePrice)`, que calcula el logaritmo natural de `1 + SalePrice`. Esto comprime el rango de precios y da mayor peso a las diferencias proporcionales. Por ejemplo, una diferencia de $20,000 tiene mayor impacto en la pérdida para una vivienda de $100,000 que para una de $500,000.

Aplicamos `torch.expm1(predictions_log)` a la salida del modelo para recuperar el precio estimado en dólares. Conservamos los precios originales para calcular el MAE en dólares.

## Implementación en PyTorch

```python
from torch import nn

# X_train_processed contiene las características ya preprocesadas.
n_features = X_train_processed.shape[1]

model = nn.Sequential(
    nn.Linear(n_features, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)
```

Para un lote de `N` viviendas, la entrada tiene forma `(N, n_features)` y la salida, `(N, 1)`. Al calcular la pérdida, los precios reales también deben tener forma `(N, 1)`.

## Entrenamiento y evaluación

Durante el entrenamiento, `nn.L1Loss()` compara las predicciones con los precios reales transformados mediante `log1p`. El optimizador Adam puede ajustar los pesos mediante retropropagación. Para calcular el MAE en validación o prueba, se convierten primero las predicciones a dólares y se comparan con los precios originales.

Para evaluar el resultado, se divide `train.csv` en entrenamiento, validación y prueba. Se usa validación para revisar el desempeño durante el desarrollo y prueba para reportar el **MAE en dólares**, es decir, cuánto se desvía en promedio la predicción del precio real.

## Resultados

La época 90 obtuvo un MAE de validación de **USD 17,003.66**. En las 219 viviendas de prueba, el MAE fue de **USD 19,457.85**, frente a **USD 55,352.09** al predecir siempre la mediana de entrenamiento. El notebook incluye las curvas de pérdida, ejemplos de predicciones y un análisis de los errores más grandes.

Para reproducir la evaluación con los pesos guardados, ejecuta los pasos 1 a 4, la celda de recarga y los pasos 6 y 7.
