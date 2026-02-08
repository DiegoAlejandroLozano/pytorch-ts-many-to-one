# src/evaluate.py

from typing import Dict, Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch            import nn
from sklearn.metrics  import mean_absolute_error, mean_squared_error, r2_score

def _smape(y_true:np.ndarray, y_pred:np.ndarray, eps:float=1e-6)->float:
    """
    Calcula el sMAPE (Symmetric Mean Absolute Percentage Error) en porcentaje.

    ### Funcionalidad:
    - Calcula el error porcentual absoluto simétrico:
      \n
      sMAPE = mean( 200 * |y_pred - y_true| / (|y_true| + |y_pred|) )
    - Usa una máscara para evitar divisiones por cero o valores extremadamente pequeños.
    - Si no existe ningún punto válido (denominador <= eps en todos), retorna NaN.

    ### Parámetros:
    - **y_true** (*np.ndarray*): Valores reales con forma (N,).
    - **y_pred** (*np.ndarray*): Predicciones con forma (N,).
    - **eps** (*float*): Umbral mínimo para considerar el denominador como válido.

    ### Retorno:
    - (*float*): sMAPE expresado como porcentaje (0 a 200 típicamente).
      Retorna `nan` si no hay elementos válidos para calcular.

    ### Excepciones:
    - No lanza excepciones explícitas; si los arreglos no son compatibles,
      numpy puede lanzar errores de broadcasting.
    """
    denom = np.abs(y_true) + np.abs(y_pred)
    mask  = denom > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(200.0 * np.abs(y_pred[mask]-y_true[mask]) / denom[mask]))

class SimpleEvaluator:
    """
    Evaluador para modelos de forecasting en AirPassengers, calculando métricas en escala ORIGINAL.

    ### Descripción:
    Esta clase evalúa un modelo PyTorch (por ejemplo una LSTM) usando un `DataLoader` y
    calcula métricas de desempeño en la **escala original de pasajeros**, invirtiendo
    primero el escalado (`StandardScaler`) y, opcionalmente, la transformación logarítmica.

    ### Objetivo:
    - El modelo normalmente produce predicciones en escala estandarizada (z-score).
    - Este evaluador:
        1) recolecta `y_hat` y `y` en escala escalada,
        2) invierte el scaler (y log si aplica),
        3) calcula métricas interpretables en la escala real.

    ### Supuestos:
    - **horizon=1**: tanto `y` como `y_hat` son vectores 1D con forma (N,).
    - El `scaler` fue ajustado con **una sola feature** (Passengers).
    - Si `use_log=True`, se asume que se aplicó `log1p` antes de escalar,
      por lo que al invertir se aplica `expm1`.

    ### Métricas calculadas (escala original):
    - **MAE**: Mean Absolute Error
    - **RMSE**: Root Mean Squared Error
    - **R2**: Coeficiente de determinación
    - **sMAPE**: Symmetric Mean Absolute Percentage Error

    ### Atributos:
    - **model** (*nn.Module*): Modelo a evaluar.
    - **scaler** (*StandardScaler*): Escalador requerido para invertir la escala.
    - **use_log** (*bool*): Indica si se debe aplicar `expm1` al invertir.
    - **device** (*str*): Dispositivo donde se ejecuta la evaluación ("cpu" o "cuda").

    ### Nota:
    Este evaluador usa `torch.no_grad()` para evitar cómputo de gradientes y mejorar rendimiento.
    """
    def __init__(self, model:nn.Module, *, scaler, use_log:bool=False, device:str="cpu"):
        """
        Inicializa el evaluador configurando modelo, scaler y parámetros de inversión.

        ### Funcionalidad:
        - Valida que exista un `scaler` para poder invertir la escala.
        - Mueve el modelo al dispositivo indicado.
        - Guarda la configuración de `use_log` y `device`.

        ### Parámetros:
        - **model** (*nn.Module*): Modelo PyTorch ya construido (por ejemplo LSTM/GRU).
        - **scaler** (*StandardScaler*): Escalador ajustado con train para Passengers (1 feature).
        - **use_log** (*bool*): Si True, aplica `expm1` después de invertir el escalado.
        - **device** (*str*): Dispositivo de ejecución ("cpu" o "cuda").

        ### Retorno:
        - (*None*): Inicializa atributos internos.

        ### Excepciones:
        - **ValueError**: Si `scaler` es None (no se podría invertir el escalado).
        """
        if scaler is None:
            raise ValueError("Se requiere 'scaler' para invertir el escalado.")
        
        self.model   = model.to(device)
        self.scaler  = scaler
        self.use_log = use_log
        self.device  = device

    @staticmethod
    def _to_np(x:torch.Tensor) -> np.ndarray:
        """
        Convierte un tensor de PyTorch a `np.ndarray` de forma segura para evaluación.

        ### Funcionalidad:
        - Desconecta el tensor del grafo de cómputo (`detach()`).
        - Mueve a CPU (`cpu()`).
        - Convierte a numpy (`numpy()`).

        ### Parámetros:
        - **x** (*torch.Tensor*): Tensor a convertir.

        ### Retorno:
        - (*np.ndarray*): Arreglo numpy con los mismos valores.

        ### Excepciones:
        - No lanza excepciones explícitas.
        """
        return x.detach().cpu().numpy()
    
    def _inverse_1d(self, z:np.ndarray) -> np.ndarray:
        """
        Invierte la transformación del target: StandardScaler (1 feature) y log (opcional).

        ### Funcionalidad:
        - Recibe un vector 1D en escala escalada (z-score).
        - Invierte el `StandardScaler` ajustado con una sola variable (Passengers).
        - Si `use_log=True`, aplica `np.expm1` para volver a escala real
          (inverso de `np.log1p`).

        ### Parámetros:
        - **z** (*np.ndarray*): Vector 1D en escala escalada con forma (N,).

        ### Retorno:
        - (*np.ndarray*): Vector 1D en escala original (Passengers) con forma (N,).

        ### Excepciones:
        - **ValueError**: Puede ocurrir si el `scaler` recibe una forma no compatible.
        """
        inv = self.scaler.inverse_transform(z.reshape(-1, 1)).reshape(-1)
        if self.use_log:
            inv = np.expm1(inv)
        return inv
    
    def evaluate(self, dl:DataLoader, *, return_predictions:bool=False, verbose:bool=True) -> Dict[str, Any]:
        """
        Evalúa el modelo sobre un DataLoader y calcula métricas en la escala original.

        ### Funcionalidad:
        - Coloca el modelo en modo evaluación (`model.eval()`).
        - Itera sobre el `DataLoader` sin gradientes (`torch.no_grad()`).
        - Obtiene predicciones `y_hat` y valores reales `y` en escala escalada.
        - Concatena todos los batches en vectores 1D.
        - Invierte escalado (y log opcional) para obtener:
            - `y_true_original`
            - `y_pred_original`
        - Calcula métricas en escala original:
            - MAE, RMSE, R2, sMAPE
        - Opcionalmente imprime las métricas.
        - Opcionalmente retorna predicciones y valores reales para análisis posterior.

        ### Parámetros:
        - **dl** (*DataLoader*): DataLoader de validación o prueba.
        - **return_predictions** (*bool*): Si True, incluye `y_true_original` y `y_pred_original` en la salida.
        - **verbose** (*bool*): Si True, imprime las métricas por consola.

        ### Retorno:
        - (*Dict[str, Any]*): Diccionario con:
            - **metrics_original** (*dict*): Métricas en escala original:
              {"MAE": ..., "RMSE": ..., "R2": ..., "sMAPE": ...}
            - (opcional) **y_true_original** (*np.ndarray*): Valores reales en escala original.
            - (opcional) **y_pred_original** (*np.ndarray*): Predicciones en escala original.

        ### Excepciones:
        - **RuntimeError**: Si hay incompatibilidades de dispositivo (CPU/CUDA) o formas en el forward del modelo.
        - **ValueError**: Si ocurre un problema al invertir el escalado con `_inverse_1d`.
        """
        device   = torch.device(self.device)
        use_cuda = (device.type=="cuda")
        self.model.eval()
        preds_sc, true_sc = [], []
        with torch.no_grad():
            for X, y in dl:
                X, y  = X.to(self.device, non_blocking=use_cuda), y.to(self.device, non_blocking=use_cuda)
                y_hat = self.model(X)
                preds_sc.append(self._to_np(x=y_hat))
                true_sc.append(self._to_np(x=y))

        y_pred_sc = np.concatenate(preds_sc, axis=0) # (N,)
        y_true_sc = np.concatenate(true_sc, axis=0)  # (N,)

        # Volver a PASAJEROS
        y_pred = self._inverse_1d(z=y_pred_sc)
        y_true = self._inverse_1d(z=y_true_sc)

        # Métricas en escala original
        mae     = mean_absolute_error(y_true=y_true, y_pred=y_pred)
        mse     = mean_squared_error(y_true=y_true, y_pred=y_pred)
        rmse    = float(np.sqrt(mse))
        smape   = _smape(y_true=y_true, y_pred=y_pred)
        r2      = r2_score(y_true=y_true, y_pred=y_pred)
        metrics = {"MAE":mae, "RMSE":rmse, "R2":r2, "sMAPE": smape} 

        if verbose:
            print("\n=== Evaluación (escala original) ===")     
            print(", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        out:Dict[str, Any] = {"metrics_original":metrics}
        
        if return_predictions:
            out["y_true_original"] = y_true
            out["y_pred_original"] = y_pred
        
        return out