# ✈️ AirPassengers Forecasting with LSTM (PyTorch)
### Predicción de pasajeros (horizon=1) con ventanas deslizantes y evaluación en escala original

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Time Series](https://img.shields.io/badge/Time%20Series-Forecasting-blue?style=flat)
![Model](https://img.shields.io/badge/Model-LSTM-orange?style=flat)

Este repositorio implementa un **pipeline modular y reproducible** para **forecasting de series temporales** usando el dataset **AirPassengers**.  
El enfoque es **many-to-one** con **horizon = 1**: a partir de una ventana de longitud `seq_len`, el modelo predice el **siguiente** valor de pasajeros.

---

## ✅ Qué incluye este proyecto

- **DataModule** simple para:
  - lectura del CSV
  - split temporal *train/val/test*
  - transformaciones opcionales (`log1p`)
  - escalado con `StandardScaler` (solo columna objetivo)
  - creación de **ventanas deslizantes**
  - creación de **DataLoaders** listos para PyTorch
- **Modelo LSTM** (`AirPassengersRegressor`) con:
  - múltiples capas (`num_layers`)
  - tamaño de estado oculto configurable (`hidden_size`)
  - dropout entre capas
  - inicialización recomendada (Xavier/Orthogonal + forget gate bias)
- **Entrenamiento** con:
  - `MSELoss`
  - optimizador `Adam` o `SGD`
  - AMP (precisión mixta) si hay CUDA
  - gradient clipping (`clip_grad_norm_`)
  - guardado del mejor checkpoint por **menor RMSE de validación**
- **Evaluación** en **escala original (pasajeros)**:
  - inversión del escalado (y del log si aplica)
  - métricas: MAE, RMSE, R2, sMAPE
- **Curvas de entrenamiento** (RMSE train vs val) guardadas en `reports/`

---

## 📦 Requisitos

- Python 3.9+ (recomendado 3.10/3.11)
- Dependencias principales:
  - `torch`
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `matplotlib`

### Instalación rápida

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -U pip
pip install torch numpy pandas scikit-learn matplotlib
```

> Si tienes un `requirements.txt`, reemplaza el último comando por:  
> `pip install -r requirements.txt`

---

## 📄 Dataset

Este proyecto trabaja con un CSV procesado en:

```text
data/02_datos_procesados/AirPassengers.csv
```

### Columnas esperadas

El `DataModule` usa estas columnas:

- `Date` (o `date`) → fecha
- `Passengers` (o `passengers`) → variable objetivo
- `Month_sin` y `Month_cos` → **features cíclicas** del mes

> Nota: el código detecta automáticamente las columnas `date` y `passengers` ignorando mayúsculas/minúsculas.  
> Para entrenar con features cíclicas, el CSV debe incluir `Month_sin` y `Month_cos` ya calculadas.

---

## 🚀 Cómo ejecutar

Ejecuta el pipeline completo desde la raíz del proyecto:

```bash
python main.py
```

Esto realizará:

1. Carga de datos y DataLoaders (train/val/test)
2. Construcción del modelo LSTM
3. Entrenamiento y guardado del mejor modelo en `models/best_model.pth`
4. Guardado de curvas RMSE en `reports/curvas_rmse.png`
5. Evaluación final sobre `test` en escala original (pasajeros)

---

## ⚙️ Configuración principal (main.py)

En `main.py` puedes ajustar rápidamente:

### DataModule
- `seq_len`: longitud de la ventana
- `batch_size`
- `use_log`: aplica `log1p` a `Passengers` antes de escalar
- `data_path`

### Modelo
- `hidden_size`
- `num_layers`
- `dropout`
- `bidirectional` (si lo habilitas en el constructor)

### Entrenamiento
- `num_epochs`
- `learning_rate`
- `optimizer_name` (`"adam"` o `"sgd"`)
- `grad_clip`
- `weight_decay`
- `model_path`

---

## 🔁 Reproducibilidad

El proyecto fija semilla con `set_seed(seed=42)` y ajusta configuraciones de PyTorch/cuDNN para favorecer reproducibilidad.

> Importante: la reproducibilidad total puede variar según hardware/driver/CUDA.

---

## 🧪 Detalles técnicos del pipeline

### 1) Split temporal (sin fuga de información)
El split de datos respeta el orden temporal:

- train: primeros registros
- val: siguientes registros
- test: últimos registros

### 2) Transformaciones y escalado
- (Opcional) `log1p` **solo** sobre `Passengers`
- `StandardScaler` se ajusta **solo con train** y **solo sobre `Passengers`**
- `Month_sin` y `Month_cos` no se escalan (ya están en rango unitario)

### 3) Ventanas deslizantes (horizon=1)
- `X[i]` usa `seq_len` pasos
- `y[i]` es el siguiente valor (t+1) de `Passengers`

---

## 📈 Artefactos generados

Al ejecutar `main.py`, se crean:

- `models/best_model.pth` → checkpoint del mejor modelo (según RMSE en validación)
- `reports/curvas_rmse.png` → curvas de entrenamiento y validación

---

## 🧩 Módulos principales

- `src/data_loading.py`  
  `AirPassengersDataModuleSimple`: lectura → split → (log) → escalado → ventanas → DataLoaders

- `src/model.py`  
  `AirPassengersRegressor`: LSTM many-to-one con `Linear` head para horizon=1

- `src/train.py`  
  `train_regression`: entrenamiento con AMP (si CUDA), clipping y mejor checkpoint por val RMSE

- `src/evaluate.py`  
  `SimpleEvaluator`: evaluación en escala original con inversión de scaler/log y métricas