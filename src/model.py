# src/model.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from typing import Tuple

class AirPassengersRegressor(nn.Module):
  """
    Modelo de regresión para series temporales basado en LSTM, diseñado para AirPassengers (horizon=1).

    ### Descripción:
    Esta clase implementa un modelo LSTM **many-to-one**: recibe una ventana temporal de longitud `seq_len`
    con `n_features` por paso de tiempo, y predice **un único valor** (el siguiente paso de la variable objetivo).

    ### Entrada y salida:
    - **Entrada (X)**: tensor con forma **(B, seq_len, n_features)**, donde:
        - B: tamaño del batch
        - seq_len: longitud de la ventana temporal
        - n_features: número de features por timestep (ej. Passengers, Month_sin, Month_cos)
    - **Salida (y_hat)**: tensor con forma **(B,)**, es decir, una predicción por muestra del batch.

    ### Arquitectura:
    - **LSTM** (PyTorch `nn.LSTM`) con soporte para:
        - múltiples capas (`num_layers`)
        - bidireccionalidad (`bidirectional`)
        - dropout entre capas (solo si `num_layers > 1`)
    - **Head lineal** (`nn.Linear`) que transforma el último estado temporal en una salida escalar.

    ### Puntos clave:
    - Se utiliza únicamente el **último paso temporal** del output de la LSTM para predecir (many-to-one).
    - Si `bidirectional=True`, el vector del último paso temporal concatena ambas direcciones,
      por lo que su tamaño se duplica (`hidden_size * 2`).
    - Incluye un método de **inicialización personalizada** recomendado:
        - `weight_ih`: Xavier uniform
        - `weight_hh`: Orthogonal
        - `bias`: ceros con *forget gate bias* inicializado a 1 (mejora estabilidad en LSTM)

    ### Uso típico:
    - Entrenar el modelo con un DataLoader que devuelva batches:
      X: (B, seq_len, n_features), y: (B,)
    - El modelo retorna y_hat: (B,) ya alineado con el target.

    ### Nota:
    Este modelo está pensado para **horizon=1**. Para multi-horizonte, la `head` debería
    cambiar `out_features` a `horizon` y ajustar la forma de salida.
    """
  
  def __init__(
    self,
    input_shape   : Tuple[int, int], # (seq_len, n_features)
    hidden_size   : int             = 64,
    num_layers    : int             = 1,
    dropout       : float           = 0.0, # dropout entre capas LSTM (sin num_layers>1)
    bidirectional : bool            = False # Si True, concatena direcciones en el último estado
  ):
    """
      Inicializa el modelo LSTM y su capa de salida (head) para predicción horizon=1.

      ### Funcionalidad:
      - Extrae el número de features (`n_features`) desde `input_shape`.
      - Crea una LSTM con `batch_first=True` para trabajar con entradas (B, seq_len, n_features).
      - Configura dropout **solo si** `num_layers > 1` (comportamiento estándar en PyTorch).
      - Construye una capa lineal que mapea el último estado temporal a una salida escalar.
      - Aplica inicialización personalizada con `_reset_parameters()`.

      ### Parámetros:
      - **input_shape** (*Tuple[int, int]*): Forma de entrada esperada: (seq_len, n_features).
      - **hidden_size** (*int*): Tamaño del estado oculto de la LSTM.
      - **num_layers** (*int*): Número de capas apiladas en la LSTM.
      - **dropout** (*float*): Dropout entre capas LSTM (solo efectivo si `num_layers > 1`).
      - **bidirectional** (*bool*): Si True, usa LSTM bidireccional (concatena ambas direcciones).

      ### Retorno:
      - (*None*): Inicializa los componentes del modelo.

      ### Excepciones:
      - No lanza excepciones explícitas. Errores típicos pueden aparecer si `input_shape`
        no tiene el formato esperado o si se envían tipos inválidos.
    """
    super().__init__()

    _, n_features      = input_shape
    self.hidden_size   = hidden_size
    self.num_layers    = num_layers
    self.bidirectional = bidirectional

    self.lstm = nn.LSTM(
      input_size    = n_features,
      hidden_size   = hidden_size,
      num_layers    = num_layers,
      batch_first   = True,
      dropout       = dropout if num_layers > 1 else 0.0,
      bidirectional = bidirectional
    )

    # Tamaño del vector del último paso temporal (concat direcciones si bidirectional)
    last_dim = hidden_size * (2 if bidirectional else 1)

    # Mapeo del último estado a 'horizon' pasos
    self.head = nn.Linear(in_features=last_dim, out_features=1)

    self._reset_parameters()

  def _reset_parameters(self):
    """
      Inicializa los parámetros de la LSTM y la capa lineal usando heurísticas recomendadas.

      ### Funcionalidad:
      - Inicializa los parámetros de la LSTM:
          - **weight_ih** (input-hidden): Xavier uniform
          - **weight_hh** (hidden-hidden): Orthogonal
          - **bias**: ceros, con *forget gate bias* inicializado a 1
      - Inicializa la capa `head`:
          - **weight**: Xavier uniform
          - **bias**: ceros

      ### ¿Por qué forget gate bias = 1?
      - En LSTM, inicializar el sesgo de la compuerta de olvido en 1 ayuda a retener
        información al inicio del entrenamiento, mejorando estabilidad y convergencia.

      ### Parámetros:
      - (*None*): Usa los parámetros internos del modelo.

      ### Retorno:
      - (*None*): Modifica los pesos in-place.

      ### Excepciones:
      - No lanza excepciones explícitas.
    """
    # Inicialización recomendada para LSTM/Linear (Xavier/Orthogonal)
    for name, param in self.lstm.named_parameters():
      if 'weight_ih' in name:
        nn.init.xavier_uniform_(param)
      elif "weight_hh" in name:
        nn.init.orthogonal_(param)
      elif "bias" in name:
        nn.init.zeros_(param)
        hidden = self.hidden_size
        param.data[hidden:2*hidden] = 1.0

    nn.init.xavier_uniform_(self.head.weight)
    nn.init.zeros_(self.head.bias)  

  def forward(self, x:torch.Tensor) -> torch.Tensor:
    """
      Ejecuta el forward pass del modelo para producir predicciones horizon=1.

      ### Funcionalidad:
      - Pasa la entrada por la LSTM, obteniendo:
          - `out`: secuencia de salidas para cada timestep (B, seq_len, last_dim)
      - Selecciona el último timestep:
          - `last = out[:, -1, :]` con forma (B, last_dim)
      - Proyecta el vector `last` a una salida escalar mediante la capa lineal `head`:
          - `y_hat = head(last)` con forma (B, 1)
      - Convierte la salida final a forma (B,) usando `squeeze(-1)`.

      ### Parámetros:
      - **x** (*torch.Tensor*): Tensor de entrada con forma (B, seq_len, n_features).

      ### Retorno:
      - (*torch.Tensor*): Predicción con forma (B,), una por muestra del batch.

      ### Excepciones:
      - **RuntimeError**: Si la forma de `x` no es compatible con la LSTM
        o hay inconsistencias de dispositivo (CPU/CUDA).
    """
    out, _ = self.lstm(x)    # out: (B, seq_len, last_dim)
    last   = out[:, -1, :]   # (B, last_dim)
    y_hat  = self.head(last) # (B,1)
    return y_hat.squeeze(-1) # (B,)
  
# ---------- Prueba ----------
def main():

  # número de pasos de tiempo y de características
  seq_len    = 12
  n_features = 3

  # Crear modelo
  model = AirPassengersRegressor(input_shape=(seq_len, n_features))

  # Simular un batch con cuatro muestras
  X = torch.randn(4, seq_len, n_features)

  # Pasar por el modelo
  y_hat = model(X)

  # Mostrar forma y valores
  print(f"Entrada X shape: {X.shape}")
  print(f"Salida y_hat shape: {y_hat.shape}")
  print(f"Predicciones:\n{y_hat}")

if __name__ == "__main__":
  main()