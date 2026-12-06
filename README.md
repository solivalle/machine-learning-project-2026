# Proyecto final de Introducción a Deep Learning

**Estudiante.** Sergio Rolando Oliva del Valle
**Carne.** 26005694
**Usuario de Git.** `solivalle`  
**Universidad.** Universidad Galileo

El proyecto aplica tres arquitecturas de redes neuronales a problemas con datos tabulares, imágenes y series temporales.

## Modelos y datasets

| Modelo | Tarea | Dataset de Kaggle | Estado |
| --- | --- | --- | --- |
| MLP | Predecir el precio de venta de una casa. | [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) | Entrenado y evaluado |
| CNN | Clasificar una imagen según el tipo de señal de tráfico. | [GTSRB – German Traffic Sign Recognition Benchmark](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) | [Entrenada y evaluada](02_CNN.ipynb) |
| LSTM | Predecir el cierre de Apple en la siguiente sesión a partir de los 30 cierres anteriores. | [S&P 500 Stock Data](https://www.kaggle.com/datasets/camnugent/sandp500) | [Entrenada y evaluada](03_RNN.ipynb) |

## MLP para precios de casas

El dataset contiene 1,460 viviendas etiquetadas de Ames, Iowa. El notebook [01_MLP.ipynb](01_MLP.ipynb) usa el 70 % para entrenamiento, el 15 % para validación y el 15 % para prueba. El preprocesamiento se ajusta solo con entrenamiento e incluye imputación, estandarización y codificación *one-hot*.

La red recibe 310 características. Tiene dos capas densas de 64 y 32 neuronas con ReLU y una salida lineal que predice `log1p(SalePrice)`. Sus **22,017 parámetros** se entrenan con Adam y pérdida absoluta en escala logarítmica. Para calcular el MAE en dólares, se convierten las predicciones con `expm1`. [Detalle de la arquitectura y los resultados](01_MLP.ipynb)

| Resultado | MAE |
| --- | ---: |
| Validación en la mejor época (90) | USD 17,003.66 |
| Prueba con 219 viviendas | USD 19,457.85 |
| Referencia en prueba (mediana de entrenamiento) | USD 55,352.09 |

En esta división, el MLP redujo el MAE de prueba alrededor de un 65 % frente a la referencia. El notebook muestra la distribución de precios, las curvas de pérdida y ejemplos de aciertos y errores. Los casos de mayor error muestran que el MAE promedio puede ocultar desviaciones grandes en viviendas individuales.

## CNN para señales de tráfico

El notebook [02_CNN.ipynb](02_CNN.ipynb) clasifica imágenes RGB de 32 × 32 en 43 clases. Usa tres bloques convolucionales y separa entrenamiento y validación por secuencia de fotos. Los pesos de la época 11, seleccionados por F1 macro de validación, obtuvieron **93.58 % de exactitud**, **93.07 % de precisión macro**, **90.09 % de recall macro** y **0.9101 de F1 macro** en 12,630 imágenes de prueba. El notebook incluye las curvas, la matriz de confusión y ejemplos de aciertos y errores.

Para reproducir la CNN, coloca el dataset extraído en `German Traffic Sign Recognition Benchmark/` con `Train.csv`, `Test.csv` y sus carpetas de imágenes. Ejecuta los pasos 1 a 5 con el mismo entorno. Si ya tienes `cnn_traffic_signs.pt`, ejecuta los pasos 1 a 3, la celda de recarga y el paso 5.

## LSTM para precios de cierre de Apple

El notebook [03_RNN.ipynb](03_RNN.ipynb) usa ventanas de 30 cierres de Apple (`AAPL`) para pronosticar la siguiente sesión. La división es cronológica y el escalado se ajusta solo con entrenamiento. El modelo tiene una capa LSTM de 32 unidades y una salida lineal. En las 185 sesiones de prueba obtuvo un **MAE de USD 6.57**, frente a **USD 1.47** de la referencia del último cierre. La comparación muestra que, en este período, repetir el último cierre fue más preciso que usar la LSTM.

Para reproducir la LSTM, conserva la ruta `S&P 500 stock data/individual_stocks_5yr/individual_stocks_5yr/AAPL_data.csv` al extraer el dataset. Ejecuta los pasos 1 a 5 con el mismo entorno. Si ya tienes `lstm_aapl.pt`, ejecuta los pasos 1 a 3, la celda de recarga y el paso 5.

## Instalación y ejecución

Desde la carpeta del proyecto, crea un entorno virtual e instala las dependencias del MLP. En macOS o Linux, ejecuta:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab torch pandas scikit-learn matplotlib
jupyter lab
```

1. Descarga `train.csv` de Ames Housing desde Kaggle y colócalo en `house-prices-advanced-regression-techniques/train.csv`, bajo la raíz del proyecto.
2. Abre `01_MLP.ipynb` en JupyterLab y selecciona el kernel de Python del entorno `.venv`.
3. Ejecuta los pasos 1 a 5 para preparar los datos y entrenar. El paso 5 genera `mlp_house_prices.pt` con los mejores pesos y el historial. Ejecuta los pasos 6 y 7 para evaluar y generar las gráficas.
4. Si ya tienes el archivo de pesos y reiniciaste el kernel, ejecuta los pasos 1 a 4, la celda **Recargar el modelo entrenado** y los pasos 6 y 7.

Las carpetas con los datasets, el entorno virtual, los respaldos automáticos de Jupyter y el archivo de pesos generado se conservan localmente y están excluidos de Git mediante [`.gitignore`](.gitignore).

## Conclusiones y aprendizajes

- **MLP.** Redujo el MAE de prueba alrededor de un 65 % frente a la mediana de entrenamiento. Revisar las predicciones individuales mostró que, aun con esa mejora, algunas viviendas tuvieron errores grandes.
- **CNN.** Alcanzó un F1 macro de 0.9101. El promedio macro dio el mismo peso a las 43 clases y la matriz de confusión permitió identificar qué pares de señales se confundieron con mayor frecuencia.
- **LSTM.** Obtuvo un MAE de USD 6.57 frente a USD 1.47 del último cierre observado. La evaluación cronológica y la comparación con esa referencia mostraron que repetir el último cierre fue más preciso durante el período de prueba.
