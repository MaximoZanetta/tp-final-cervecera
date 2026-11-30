# Predicción de consumo energético industrial

**Trabajo Práctico Final 2026 — Laboratorio de Datos II**

Predicción del consumo diario de refrigeración (`Frio (Kw)`) de una planta cervecera para el día D+1, utilizando información disponible hasta el cierre del día D.

## Resultados — v2.0.0

| Modelo | MAE en Test interno |
|---|---:|
| Persistencia | 3287,63 |
| Media móvil de 7 días | 3014,69 |
| **LASSO (alpha = 100)** | **2930,67** |

Evaluación sobre los mismos 163 pares observados, del 07/05/2023 al 23/10/2023 (fechas D del calendario candidato). Mejora frente al mejor baseline: **2,79 %**. MAE de validación: 1911,95. El resultado interno es inferior a 3000, pero no demuestra el cumplimiento de la meta en el Test oculto 2024–2025, que no se ha utilizado. 

## 1. Clonar e instalar

Con Git y Conda instalados:

```bash
git clone https://github.com/MaximoZanetta/tp-final-cervecera.git
cd tp-final-cervecera
conda create -n cervecera_env python=3.12 -y
conda activate cervecera_env
python -m pip install uv
uv pip install -r requirements.txt
python --version
```

Ejecutar todos los comandos desde la raíz del repositorio con `cervecera_env` activado. Para usar Jupyter, puede registrarse el kernel:

```bash
python -m ipykernel install --user --name cervecera_env --display-name cervecera_env
```

## 2. Datos e integridad

Los Excel originales se obtienen del aula virtual de la materia y se copian a `data/`, con los nombres usados en este proyecto (diferentes de los indicados en la consigna):

```text
data/Totalizadores Planta 2020_2022.xlsx
data/Totalizadores Planta - 2021_2023.xlsx
data/Totalizadores Planta 2022_2023.xlsx
```

No se versionan los Excel. El entrenamiento utiliza exclusivamente estas tres fuentes y verifica sus hashes SHA-256 contra `data/checksums.json`. No se deben modificar los hashes para aceptar fuentes distintas. El Excel oculto 2024–2025 se reserva para la evaluación de la cátedra.

Para verificar las fuentes sin entrenar:

```bash
python -c "import sys; sys.path.insert(0, 'src'); import preprocessing_pipeline as pp; pp.verificar_fuentes()"
```

El dataset procesado de v2.0.0 y su manifiesto se guardan en `data/processed/v2.0.0/`. Los artefactos anteriores de v1.0.0 se conservan por trazabilidad. El registro identifica el dataset de cada versión; no debe confundirse el CSV histórico de v1.0.0 con el de v2.0.0.

## 3. Predecir con el modelo existente

No es necesario disponer de los tres Excel históricos ni repetir el entrenamiento. Se necesita el modelo serializado, el registro y el Excel compatible que se desea predecir. Usar únicamente archivos de modelo propios y de procedencia confiable.

```bash
python src/predict.py "data/Totalizadores Planta de Cerveza 2024_2025.xlsx" --version 2.0.0
```

El nombre anterior es un ejemplo del archivo oculto; reemplazarlo por su ruta real. La opción `--version` acepta `2.0.0` o `v2.0.0`. Sin ella, el predictor usa la entrada `latest` del registro, que debe apuntar a una versión compatible con el código actual. La versión v1.0.0 requiere su código histórico.

Opciones:

```bash
python src/predict.py "data/nuevo.xlsx" --version 2.0.0 --output results/predicciones_verificacion.csv --sin-evaluar
```

El MAE se informa por defecto si existen cierres observados válidos de D+1; con `--sin-evaluar` solo se generan predicciones. Las etiquetas no se usan para ajustar el modelo en inferencia.

**Contrato de entrada.** El predictor obtiene las dependencias del modelo ajustado. Para v2.0.0, las hojas y columnas requeridas son:

| Hoja | Columnas (además de `DIA` y `HORA`) |
|---|---|
| Consolidado EE | `Frio (Kw)`, `Linea 4 (Kw)` |
| Totalizadores Energia | `KW Secador Kaeser`, `KW Mycom 7`, `KW Cond 5. 6 y 9`, `KW Cond 11. 12 y 13`, `KW Mycom 6`, `Kw Molino` |
| Consolidado Aire | `Aire Envasado (M3)`, `Totaliador_Aire_L4` |
| Consolidado GasVapor | `Tot Vap Lav L3 / Hora`, `Tot_Vapor_CIP_Bodega` |

Las hojas y columnas se buscan por nombre, no por posición. Se permiten hojas y columnas adicionales y cambios de orden. Si falta un requisito, el script informa qué falta y termina con error. Para consultar el contrato del modelo registrado:

```bash
python -c "import sys; sys.path.insert(0, 'src'); import predict, preprocessing_pipeline as pp; p,_=predict.load_model('2.0.0'); print(pp.columnas_requeridas(p['preparacion']))"
```

**Salida:** `results/predicciones.csv`, con una fila por jornada válida y dos columnas: `fecha` (día D) y `prediccion_frio_kw` (predicción para D+1). Se ordena por fecha, sin duplicados ni predicciones no finitas. Las jornadas sin objetivo observado pueden recibir predicción, pero no integran el MAE.

## 4. Reproducir el desarrollo

Se recomienda un clon de verificación independiente, con los tres Excel originales y el entorno instalado. No sobrescribir los artefactos oficiales.

Abrir los notebooks en orden (`eda.ipynb`, `preprocesamiento.ipynb`, `modelado.ipynb`):

```bash
python -m jupyter notebook notebooks/
```

El preprocesamiento se puede ejecutar desde la terminal. Sin destino, trabaja en memoria; con `--destino` exporta a un directorio nuevo o vacío:

```bash
python src/preprocessing_pipeline.py
python src/preprocessing_pipeline.py --destino data/verificacion_preprocesamiento
```

La preparación utiliza cierres de 23:59, control de totalizadores, consolidación de fuentes, calendario consecutivo candidato, imputación histórica, lags, medias móviles, variables intradiarias, calendario D+1 y selección LASSO/Random Forest. Se recuperan cierres estimados exclusivamente como predictores, nunca como etiquetas. El target se alinea con el día calendario D+1 y no con el siguiente registro disponible.

| Partición | Filas | Características |
|---|---:|---:|
| Train | 759 | 20 |
| Validation | 162 | 20 |
| Test interno | 163 | 20 |
| Total | 1084 | 20 |

Se purgan los pares que cruzan fronteras temporales. El CSV se guarda sin escalar; los modelos lineales incorporan `StandardScaler` en su pipeline. Los transformadores y la selección se ajustan dentro de cada fold temporal. Para el modelo final se reajustan con Train + Validation (921 pares). Las características del dataset exportado corresponden al ajuste Train y pueden diferir de las seleccionadas para el modelo final.

Para reproducir la búsqueda sin guardar otra versión:

```bash
python src/train_model.py
```

Se comparan persistencia, media móvil, Ridge, LASSO, Random Forest, XGBoost y LightGBM. Se prueban 36 configuraciones (18 por objetivo: nivel y cambio) mediante tres folds temporales y se selecciona por MAE en Validation. La semilla es 42 para los estimadores aleatorios utilizados.

Para reproducir también el registro y la evaluación interna, **solo en un clon de verificación**, utilizar un identificador libre (por ejemplo, 2.0.1, si no existe):

```bash
python src/train_model.py --version 2.0.1
```

Este comando agrega registros a `results/experiment_logs.csv`, genera el dataset y linaje de esa versión, guarda el modelo y actualiza el registro. No sobrescribe versiones existentes. La copia de verificación no debe publicarse ni activarse como una versión oficial. Se esperan métricas equivalentes; el timestamp y la serialización pueden diferir. No se utilizará el Test interno para elegir nuevas configuraciones.

## 5. Verificaciones

Prueba de equivalencia entre entrenamiento y predictor usando los tres Excel históricos y el intervalo de Test interno:

```bash
python src/predict.py "data/Totalizadores Planta 2020_2022.xlsx" "data/Totalizadores Planta - 2021_2023.xlsx" "data/Totalizadores Planta 2022_2023.xlsx" --version 2.0.0 --desde 2023-05-07 --hasta 2023-10-23 --corte-lectura 2023-10-26 --evaluar --output results/predicciones_verificacion.csv
```

Resultado local comprobado: 166 predicciones, 163 pares con objetivo observado y MAE 2930,67. La prueba comprueba consistencia del pipeline, no desempeño independiente.

Pruebas de robustez locales superadas (7/7): Excel sintético válido, extras, columnas reordenadas, incorporación de días futuros sin cambiar predicciones anteriores en el caso ensayado, hoja faltante, columna faltante y versión inexistente. Se realizaron mediante un script temporal externo al repositorio. La instalación y reproducción desde un clon limpio todavía deben verificarse antes de la entrega.

El predictor comprueba el SHA-256 del `.pkl`. Para comprobar adicionalmente el dataset y el modelo registrados:

```bash
python -c "import json,hashlib; from pathlib import Path; r=json.loads(Path('models/model_registry.json').read_text(encoding='utf-8'))['models']['v2.0.0']; assert hashlib.sha256(Path(r['dataset']).read_bytes()).hexdigest()==r['dataset_sha256']; assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['modelo_sha256']; print('SHA-256 OK')"
```

## 6. Estructura principal

```text
data/
  checksums.json
  processed/
    dataset_final.csv          # legado v1.0.0
    data_lineage.json          # legado v1.0.0
    v2.0.0/
      dataset_final.csv
      data_lineage.json
      checksums.json
models/
  modelo_v1.0.0.pkl
  modelo_v2.0.0.pkl
  model_registry.json
notebooks/
  eda.ipynb
  preprocesamiento.ipynb
  modelado.ipynb
src/
  auxiliar_functions.py
  preprocessing_pipeline.py
  train_model.py
  predict.py
results/
  experiment_logs.csv
  predicciones.csv
.gitignore
.gitattributes
README.md
requirements.txt
consigna.md
```

## 7. Versionado y limitaciones

El registro conserva hiperparámetros, características, métricas, rutas, hashes y el commit informado al entrenar. El `.pkl` v2.0.0 incluye el estimador, los transformadores ajustados, el detector y contexto histórico para las ventanas temporales. Su distribución requiere que esté autorizado incluir ese contexto industrial. La activación de `latest`, la trazabilidad del commit de entrenamiento y el tag semántico deben quedar verificados al cerrar la revisión.

La reconstrucción de fechas es una hipótesis respaldada por el solapamiento de fuentes, no una certificación del calendario absoluto (incluida la excepción de agosto de 2023). La comparación interna reportó una mejora de solo 2,79 % frente a la media móvil; no supera el umbral práctico de reemplazo de 372 unidades de MAE estimado en Validation. No se interpreta el error de predicción como ahorro energético. El nombre de la variable y las métricas siguen la convención de la consigna; se trabaja con cierres acumulados diarios.

El criterio decisivo pendiente es la evaluación con el Excel oculto 2024–2025 de la cátedra: superar ambos baselines y obtener MAE < 3000. Los notebooks documentan los experimentos y las decisiones metodológicas.
