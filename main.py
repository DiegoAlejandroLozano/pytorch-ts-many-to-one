# main.py

import os, torch, random

from torch      import nn
from matplotlib import pyplot as plt

import numpy as np

from src.data_loading import AirPassengersDataModuleSimple
from src.model        import AirPassengersRegressor
from src.train        import train_regression
from src.evaluate     import SimpleEvaluator

# ---------- Reproducibilidad ----------
def set_seed(seed:int=42):
    """
    Fija semillas y configuraciones para mejorar la reproducibilidad de experimentos en PyTorch.

    ### Funcionalidad:
    - Establece semillas para:
        - **random** (Python)
        - **numpy**
        - **torch** (CPU)
        - **torch** (GPU: todas las GPUs disponibles)
    - Configura opciones de cuDNN para favorecer determinismo:
        - `torch.backends.cudnn.deterministic = True`
        - `torch.backends.cudnn.benchmark = False`
    - Controla el uso de algoritmos deterministas con:
        - `torch.use_deterministic_algorithms(False)`

    ### Nota importante:
    - Activar determinismo total puede reducir rendimiento y, dependiendo del hardware/ops,
      puede no ser 100% determinista en todos los casos.
    - En este proyecto se fuerza determinismo en cuDNN, pero se mantiene
      `use_deterministic_algorithms(False)` para evitar restricciones/errores con ciertas operaciones.

    ### Parámetros:
    - **seed** (*int*): Semilla a utilizar para todos los generadores pseudoaleatorios.

    ### Retorno:
    - (*None*): Modifica configuraciones globales de aleatoriedad y backends.

    ### Excepciones:
    - No lanza excepciones explícitas. Algunas configuraciones podrían generar warnings o errores
      en entornos específicos si se habilitan algoritmos deterministas estrictos.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(False)
# -------------------------------------

def main():
    """
    Script principal del proyecto AirPassengers: preparación de datos, entrenamiento, curvas y evaluación.

    ### Descripción:
    Este script ejecuta un flujo completo de experimentación para predicción de pasajeros en AirPassengers
    usando un modelo LSTM many-to-one (**horizon=1**). Incluye:

    1) **Reproducibilidad**
       - Fija semillas para garantizar consistencia entre ejecuciones.

    2) **Carga y preparación de datos**
       - Construye DataLoaders de train/val/test usando `AirPassengersDataModuleSimple`.
       - Genera ventanas deslizantes de longitud `seq_len`.
       - Ajusta un `StandardScaler` con train e invierte la escala en evaluación.

    3) **Construcción del modelo**
       - Instancia `AirPassengersRegressor` (LSTM) con la forma de entrada detectada.

    4) **Entrenamiento**
       - Entrena el modelo con `train_regression`, guardando el mejor checkpoint por RMSE de validación.

    5) **Visualización**
       - Grafica y guarda curvas de RMSE de entrenamiento y validación en `reports/curvas_rmse.png`.

    6) **Evaluación final**
       - Evalúa el conjunto de prueba en **escala original** usando `SimpleEvaluator`.
       - Imprime métricas finales en consola.

    ### Configuración por defecto en este archivo:
    - `seq_len`: 6
    - `use_log`: True (log1p sobre Passengers antes del escalado)
    - `batch_size`: 64
    - Modelo:
        - hidden_size: 1024
        - num_layers: 2
        - dropout: 0.0
    - Entrenamiento:
        - epochs: 50
        - learning_rate: 1e-3
        - grad_clip: 1.0
        - checkpoint: `models/best_model.pth`

    ### Salidas generadas:
    - **models/best_model.pth**: Mejor estado del modelo según RMSE de validación.
    - **reports/curvas_rmse.png**: Curva de RMSE train vs val (escala escalada).
    - Impresión de métricas finales en TEST en escala original.

    ### Retorno:
    - (*None*): Ejecuta todo el pipeline y produce artefactos (modelo/figura) y métricas en consola.

    ### Excepciones:
    - **FileNotFoundError**: Si el CSV no existe en la ruta configurada.
    - **RuntimeError**: Si hay errores en forward/backward del modelo o incompatibilidades CPU/CUDA.
    - **OSError / IOError**: Si falla la escritura de archivos (checkpoint o figura).
    - **ValueError**: Si los ratios de split o `seq_len` son inválidos para la longitud de la serie.
    """
    set_seed(seed=42)    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1) Datos
    dm = AirPassengersDataModuleSimple(
        data_path  = "data/02_datos_procesados/AirPassengers.csv",
        seq_len    = 6,
        use_log    = True,
        batch_size = 64
    )
    train_dl, val_dl, test_dl, input_shape, scaler, use_log = dm.build()

    # 2) Modelo
    model = AirPassengersRegressor(
        input_shape = input_shape, 
        hidden_size = 1024, 
        num_layers  = 2,
        dropout     = 0.0
    )

    # 3) Entrenamiento
    model_path     = "models/best_model.pth"
    model, history = train_regression(
        model         = model,
        train_dl      = train_dl,
        val_dl        = val_dl,
        num_epochs    = 50,
        learning_rate = 1e-3,
        device        = device,
        model_path    = model_path,
        grad_clip     = 1.0
    )

    # 4) Curvas
    os.makedirs("reports", exist_ok=True)
    plt.figure(figsize=(9,4))
    plt.plot(history["train_rmse"], label="Train RMSE")
    plt.plot(history["val_rmse"], label="Val RMSE")
    plt.xlabel("Época")
    plt.ylabel("RMSE (Datos escalados)")
    plt.title("Curvas de entrenamiento")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/curvas_rmse.png", dpi=200)

    # 5) Cargar el mejor modelo (opcional, ya lo hace el trainer)
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)

    # 6) Evaluar en TEST (escala ORIGINAL)
    evaluator = SimpleEvaluator(model, scaler=scaler, use_log=use_log, device=device)
    final     = evaluator.evaluate(dl=test_dl, return_predictions=False, verbose=False)

    print("\n=== Métricas finales en TEST ===")
    for k, v in final["metrics_original"].items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()