# src/train.py

import math
from pathlib import Path
from typing  import Dict, List, Tuple, Optional

import torch
import torch.nn    as nn
import torch.optim as optim
from torch.utils.data import DataLoader

@torch.no_grad()
def _eval_epoch(model:nn.Module, dl_val:DataLoader, device:str, fn_perdida:nn.Module) -> Tuple[float, float]:
    """
    Evalúa el modelo durante una época (epoch) sobre un DataLoader de validación/prueba.

    ### Funcionalidad:
    - Coloca el modelo en modo evaluación (`model.eval()`).
    - Recorre el DataLoader sin calcular gradientes (`@torch.no_grad()`).
    - Ejecuta el forward en precisión mixta (AMP) **solo si** el dispositivo es CUDA.
    - Calcula la pérdida batch a batch y acumula el MSE promedio ponderado por batch_size.
    - Convierte el MSE final a RMSE.

    ### Parámetros:
    - **model** (*nn.Module*): Modelo de regresión en PyTorch (ej. LSTM).
    - **dl_val** (*DataLoader*): DataLoader de validación o prueba.
    - **device** (*str*): Dispositivo de ejecución ("cpu" o "cuda").
    - **fn_perdida** (*nn.Module*): Función de pérdida (por defecto en el entrenamiento se usa MSELoss).

    ### Retorno:
    - (*Tuple[float, float]*): Tupla con:
        - **mse** (*float*): Error cuadrático medio promedio en el conjunto evaluado.
        - **rmse** (*float*): Raíz del MSE (métrica en la misma unidad que el target escalado).

    ### Excepciones:
    - **RuntimeError**: Si hay incompatibilidades de forma entre `y_pred` y `y`,
      o errores de dispositivo (CPU/CUDA).
    """
    device   = torch.device(device)
    use_cuda = (device.type=="cuda")
    model.eval()
    loss_sum, count = 0.0, 0
    for X, y in dl_val:
        X, y      = X.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
        with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
            y_pred = model(X)
        loss      = fn_perdida(y_pred, y)
        bs        = X.size(0)
        loss_sum += loss.item() * bs
        count    += bs
    mse  = loss_sum / max(1, count)
    rmse = math.sqrt(mse)
    return mse, rmse

def train_regression(
    model         :nn.Module,
    train_dl      :DataLoader,
    val_dl        :DataLoader,
    num_epochs    :int   = 50,
    learning_rate :float = 1e-3,
    device        :str   = "cpu",
    print_every   :int   = 1,
    model_path    :str   = "models/best_model.pth",
    *,
    grad_clip      : Optional[float] = 1.0,
    optimizer_name : str             = "adam",
    weight_decay   : float           = 0.0
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Entrena un modelo de regresión (horizon=1) con validación por época y guardado del mejor checkpoint.

    ### Funcionalidad:
    - Configura el dispositivo (CPU/CUDA) y activa AMP si se entrena en GPU.
    - Entrena el modelo por `num_epochs` usando:
        - **MSELoss** como función de pérdida.
        - **Adam** (por defecto) o **SGD** como optimizador.
        - **GradScaler** para estabilidad en precisión mixta (AMP) cuando hay CUDA.
    - Evalúa en cada época sobre `val_dl` con `_eval_epoch`.
    - Guarda el mejor modelo según **menor RMSE de validación** en `model_path`.
    - Opcionalmente aplica **gradient clipping** para estabilizar el entrenamiento.
    - Retorna el modelo cargado con el mejor estado encontrado y un histórico de métricas.

    ### Parámetros:
    - **model** (*nn.Module*): Modelo PyTorch a entrenar.
    - **train_dl** (*DataLoader*): DataLoader de entrenamiento.
    - **val_dl** (*DataLoader*): DataLoader de validación.
    - **num_epochs** (*int*): Número de épocas de entrenamiento.
    - **learning_rate** (*float*): Tasa de aprendizaje del optimizador.
    - **device** (*str*): Dispositivo de ejecución ("cpu" o "cuda").
    - **print_every** (*int*): Frecuencia (en épocas) para imprimir métricas por consola.
    - **model_path** (*str*): Ruta donde se guardará el checkpoint del mejor modelo.

    ### Parámetros con keyword-only:
    - **grad_clip** (*Optional[float]*): Valor máximo para `clip_grad_norm_`.
        - Si es `None`, no se aplica clipping.
        - Recomendado para evitar explosión de gradientes en RNN/LSTM.
    - **optimizer_name** (*str*): Nombre del optimizador: `"adam"` o `"sgd"`.
    - **weight_decay** (*float*): Regularización L2 aplicada por el optimizador.

    ### Retorno:
    - (*Tuple[nn.Module, Dict[str, List[float]]]*): Tupla con:
        - **model** (*nn.Module*): Modelo con los pesos del mejor checkpoint (menor val RMSE).
        - **history** (*dict*): Histórico de métricas por época con llaves:
            - `"train_mse"` (*List[float]*)
            - `"train_rmse"` (*List[float]*)
            - `"val_mse"` (*List[float]*)
            - `"val_rmse"` (*List[float]*)

    ### Excepciones:
    - **RuntimeError**: Si ocurre algún error durante forward/backward (formas incompatibles,
      errores de GPU, etc.).
    - **OSError / IOError**: Si falla la creación de carpetas o el guardado del modelo.
    - **ValueError**: Si se configura un `device` inválido o el optimizador no es reconocido
      (en este código, cualquier valor distinto de "sgd" cae en Adam).
    """
    device     = torch.device(device)
    use_cuda   = (device.type=="cuda")
    scaler     = torch.amp.GradScaler("cuda", enabled=use_cuda)
    fn_perdida = nn.MSELoss()

    model.to(device)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    if optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    hitory                    = {"train_mse":[], "train_rmse":[], "val_mse":[], "val_rmse":[]}
    best_val_rmse, best_state = float("inf"), None

    for epoch in range(1, num_epochs+1):
        # ---- train ----
        model.train()
        loss_sum, count = 0.0, 0

        for X, y in train_dl:
            X, y = X.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                y_pred = model(X)
                loss   = fn_perdida(y_pred, y)
            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer=optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            scaler.step(optimizer=optimizer)
            scaler.update()

            bs = X.size(0)
            loss_sum += loss.item() * bs
            count    += bs

        train_mse  = loss_sum / max(1, count)
        train_rmse = math.sqrt(train_mse)

        # --- val ---
        val_mse, val_rmse = _eval_epoch(model=model, dl_val=val_dl, device=device, fn_perdida=fn_perdida)

        hitory["train_mse"].append(train_mse)
        hitory["train_rmse"].append(train_rmse)
        hitory["val_mse"].append(val_mse)
        hitory["val_rmse"].append(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state    = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            torch.save(best_state, model_path)

        if (epoch % print_every == 0) or epoch in (1, num_epochs):
            print(
                f"Ep {epoch:03d}/{num_epochs:03d} | "
                f"Train RMSE={train_rmse:.4f} | Val RMSE={val_rmse:.4f}"
            )        

    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, hitory


