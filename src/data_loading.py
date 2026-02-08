# src/data_loading.py

import math
from pathlib import Path
from typing  import Tuple, Optional

import numpy  as np
import pandas as pd
import torch

from torch.utils.data      import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

class AirPassengersDataModuleSimple:
    """
    DataModule simplificado para el dataset AirPassengers, orientado a modelos RNN/LSTM.

    ### Descripción:
    Esta clase implementa un flujo de preparación de datos de series temporales enfocado en
    un escenario simple de predicción **horizon=1** (un paso adelante), con generación de
    ventanas deslizantes (sliding windows) para entrenamiento, validación y prueba.

    ### Flujo general:
    - **Lee el dataset desde CSV**.
    - **Ordena la serie temporal** por fecha.
    - **Realiza el split temporal**: train → valid → test (sin mezclar el orden).
    - **Opcionalmente aplica log1p** a la variable objetivo (Passengers).
    - **Ajusta un StandardScaler SOLO con train** (solo sobre la columna Passengers).
    - **Transforma train/valid/test** usando el scaler entrenado.
    - **Construye ventanas** many-to-one:
        - X: secuencias de tamaño `seq_len`
        - y: siguiente valor de Passengers (t+1)
    - **Crea DataLoaders** listos para entrenamiento en PyTorch.

    ### Supuestos importantes:
    - **horizon=1** (la etiqueta y es el valor inmediatamente posterior a la ventana).
    - La columna objetivo es **Passengers** (columna 0 del arreglo construido).
    - Se incluyen variables cíclicas **Month_sin** y **Month_cos** como features adicionales.
    - Las variables cíclicas **no se escalan** (ya están en el rango del círculo unitario).

    ### Atributos principales:
    - **data_path** (*Path*): Ruta del archivo CSV.
    - **batch_size** (*int*): Tamaño de batch para los DataLoaders.
    - **seq_len** (*int*): Longitud de la ventana (número de pasos de tiempo por muestra).
    - **valid_ratio** (*float*): Proporción para el conjunto de validación.
    - **test_ratio** (*float*): Proporción para el conjunto de prueba.
    - **shuffle_train** (*bool*): Si se baraja el DataLoader de entrenamiento.
    - **num_workers** (*int*): Número de procesos para carga de batches.
    - **use_log** (*bool*): Si aplica log1p a Passengers antes de escalar.
    - **scaler** (*Optional[StandardScaler]*): Escalador ajustado con train.

    ### Retorno esperado del build():
    - DataLoader de entrenamiento, validación y prueba.
    - input_shape compatible con RNN: (seq_len, n_features)
    - scaler ajustado (para desescalar o transformar nuevos datos)
    - bandera use_log (para saber si se requiere expm1 al invertir transformaciones)
    """
    def __init__(
        self, 
        data_path     : str    = "data/02_datos_procesados/AirPassengers.csv",
        batch_size    : int    = 64,
        seq_len       : int    = 12,
        valid_ratio   : float  = 0.15,
        test_ratio    : float  = 0.15,
        shuffle_train : bool   = True,
        num_workers   : int    = 0,
        use_log       : bool   = False
    ):
        """
        Inicializa el DataModule con los parámetros de lectura, split, escalado y batching.

        ### Funcionalidad:
        - **Configura rutas y parámetros** necesarios para construir DataLoaders.
        - Define los hiperparámetros de la preparación:
          tamaño de ventana, proporciones de split, tamaño de batch y transformaciones.
        - Inicializa el atributo `scaler` en None para luego ajustarlo con train.

        ### Parámetros:
        - **data_path** (*str*): Ruta del archivo CSV procesado.
        - **batch_size** (*int*): Tamaño del batch para entrenamiento/evaluación.
        - **seq_len** (*int*): Longitud de la secuencia (ventana) usada como entrada del modelo.
        - **valid_ratio** (*float*): Proporción de validación (split temporal).
        - **test_ratio** (*float*): Proporción de prueba (split temporal).
        - **shuffle_train** (*bool*): Si el DataLoader de entrenamiento debe barajar batches.
        - **num_workers** (*int*): Número de workers para DataLoader.
        - **use_log** (*bool*): Si aplica `np.log1p` sobre la columna Passengers.

        ### Retorno:
        - (*None*): Solo configura atributos internos.

        ### Excepciones:
        - **ValueError**: Puede ocurrir indirectamente si luego `build()` detecta ratios inválidos
          (por ejemplo, splits con tamaño 0 para una serie corta).
        """
        self.data_path     = Path(data_path)
        self.batch_size    = batch_size
        self.seq_len       = seq_len
        self.valid_ratio   = valid_ratio
        self.test_ratio    = test_ratio
        self.shuffle_train = shuffle_train
        self.num_workers   = num_workers
        self.use_log       = use_log
        
        self.scaler: Optional[StandardScaler] = None        

    def build(self):
        """
        Construye los DataLoaders (train/val/test) y define metadatos para el modelo.

        ### Funcionalidad:
        - **Valida que el archivo exista**.
        - **Lee y ordena el CSV** mediante `_read_csv`.
        - **Extrae la serie** en forma matricial con features:
          `[Passengers, Month_sin, Month_cos]`.
        - **Calcula `input_shape`** como `(seq_len, n_features)`.
        - **Realiza split temporal** con `_time_split`.
        - **Opcionalmente aplica log1p** a Passengers SOLO (columna 0).
        - **Ajusta StandardScaler** SOLO con train y SOLO sobre Passengers.
        - **Escala train/val/test** usando el scaler de train.
        - **Genera ventanas** con `_make_windows` (horizon=1).
        - **Convierte a tensores PyTorch** y crea DataLoaders listos para RNN.
        - Usa `torch.Generator` con `manual_seed(42)` para reproducibilidad del shuffling.

        ### Retorno:
        - (*tuple*): Una tupla con:
            - **train_dl** (*DataLoader*): DataLoader de entrenamiento.
            - **val_dl** (*DataLoader*): DataLoader de validación.
            - **test_dl** (*DataLoader*): DataLoader de prueba.
            - **input_shape** (*Tuple[int, int]*): Forma de entrada para el modelo (seq_len, n_features).
            - **scaler** (*StandardScaler*): Escalador ajustado con train (columna Passengers).
            - **use_log** (*bool*): Indica si se aplicó log1p sobre Passengers.

        ### Excepciones:
        - **FileNotFoundError**: Si `data_path` no existe.
        - **ValueError**: Si los ratios de valid/test generan splits con tamaño inválido,
          o si la serie es muy corta para `seq_len` al construir ventanas.
        - **KeyError / IndexError**: Si el CSV no contiene columnas esperadas y `_read_csv`
          no logra identificar Date/Passengers (depende del contenido del archivo).
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"No se encontró: {self.data_path.resolve()}")
        
        # Generador reproducible
        g = torch.Generator()
        g.manual_seed(42)
        
        df                                = self._read_csv(path=self.data_path)
        serie                             = df[["Passengers", "Month_sin", "Month_cos"]].values   
        self.input_shape: Tuple[int, int] = (self.seq_len, serie.shape[1]) # (seq_len, n_features = 3)

        tr, va, te = self._time_split(series=serie, valid_ratio=self.valid_ratio, test_ratio=self.test_ratio)

        if self.use_log:
            tr[:, 0] = np.log1p(tr[:, 0])
            va[:, 0] = np.log1p(va[:, 0])
            te[:, 0] = np.log1p(te[:, 0])        

        # Se escalan únicamente los valores de la columna 'pasajeros'.
        # Las variables cíclicas no se escalan porque ya fueron transformadas
        # mediante funciones seno y coseno, quedando dentro del círculo unitario.  
        self.scaler = StandardScaler().fit(tr[:, [0]])

        tr_scaled = tr.copy()
        va_scaled = va.copy()
        te_scaled = te.copy()

        tr_scaled[:, 0] = self.scaler.transform(tr[:, [0]]).squeeze()
        va_scaled[:, 0] = self.scaler.transform(va[:, [0]]).squeeze()
        te_scaled[:, 0] = self.scaler.transform(te[:, [0]]).squeeze()

        # Ventanas (horizon=1)
        X_tr, y_tr = self._make_windows(arr=tr_scaled, seq_len=self.seq_len)
        X_va, y_va = self._make_windows(arr=va_scaled, seq_len=self.seq_len)
        X_te, y_te = self._make_windows(arr=te_scaled, seq_len=self.seq_len) 

        # Tensores para RNN: X (N, seq_len, n_features), y (N,)
        X_tr = torch.from_numpy(X_tr)
        X_va = torch.from_numpy(X_va)
        X_te = torch.from_numpy(X_te)
        y_tr = torch.from_numpy(y_tr)
        y_va = torch.from_numpy(y_va)
        y_te = torch.from_numpy(y_te)

        pin = torch.cuda.is_available()

        train_dl = DataLoader(
            dataset            = TensorDataset(X_tr, y_tr), 
            batch_size         = self.batch_size, 
            shuffle            = self.shuffle_train, 
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )
        
        val_dl = DataLoader(
            dataset            = TensorDataset(X_va, y_va),
            batch_size         = self.batch_size,
            shuffle            = False,
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )

        test_dl = DataLoader(
            dataset            = TensorDataset(X_te, y_te),
            batch_size         = self.batch_size,
            shuffle            = False,
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )

        return train_dl, val_dl, test_dl, self.input_shape, self.scaler, self.use_log

    # ----------- Utils -----------
    @staticmethod
    def _read_csv(path:Path) -> pd.DataFrame:
        """
        Lee el archivo CSV y normaliza nombres/tipos de columnas relevantes.

        ### Funcionalidad:
        - **Carga el CSV** con pandas.
        - **Detecta automáticamente** las columnas:
            - Fecha: columna cuyo nombre (lower) sea `"date"`.
            - Pasajeros: columna cuyo nombre (lower) sea `"passengers"`.
        - **Convierte la fecha** a datetime y ordena ascendente.
        - **Renombra columnas** a un esquema estándar:
            - `"Date"` y `"Passengers"`.
        - **Convierte Passengers** a `np.float32`.

        ### Parámetros:
        - **path** (*Path*): Ruta del archivo CSV.

        ### Retorno:
        - (*pd.DataFrame*): DataFrame ordenado y estandarizado con columnas:
            - `"Date"` (*datetime64[ns]*)
            - `"Passengers"` (*float32*)
            - (y las columnas adicionales que existan, como Month_sin/Month_cos, si están en el CSV)

        ### Excepciones:
        - **FileNotFoundError**: Si la ruta no existe (generalmente se captura antes en `build()`).
        - **IndexError**: Si no se encuentra una columna `"date"` o `"passengers"` en el CSV.
        - **ParserError / ValueError**: Si hay errores al parsear el CSV o convertir la fecha.
        """
        df = pd.read_csv(path)
        col_date         = [c for c in df.columns if c.lower() == "date"][0]
        col_pass         = [c for c in df.columns if c.lower() == "passengers"][0]        
        df[col_date]     = pd.to_datetime(df[col_date])
        df               = df.sort_values(col_date).reset_index(drop=True)
        df               = df.rename(columns={col_date:"Date", col_pass:"Passengers"})
        df["Passengers"] = df["Passengers"].astype(np.float32)
        return df
    
    @staticmethod
    def _time_split(series:np.ndarray, valid_ratio:float, test_ratio:float):
        """
        Realiza un split temporal (sin shuffle) de una serie multivariada.

        ### Funcionalidad:
        - Divide el arreglo respetando el orden temporal:
            - **train**: primeros `n_train` registros
            - **valid**: siguientes `n_valid` registros
            - **test** : últimos `n_test` registros
        - Calcula tamaños usando `math.floor` para valid y test.
        - Verifica que ninguno de los splits quede con tamaño 0.

        ### Parámetros:
        - **series** (*np.ndarray*): Serie multivariada con forma (N, n_features).
        - **valid_ratio** (*float*): Proporción destinada a validación.
        - **test_ratio** (*float*): Proporción destinada a prueba.

        ### Retorno:
        - (*tuple*): (train, valid, test) como arreglos numpy:
            - **train** (*np.ndarray*): (n_train, n_features)
            - **valid** (*np.ndarray*): (n_valid, n_features)
            - **test**  (*np.ndarray*): (n_test,  n_features)

        ### Excepciones:
        - **ValueError**: Si los ratios producen splits con tamaños inválidos (<= 0),
          por ejemplo cuando la serie es demasiado corta.
        """
        n       = len(series)
        n_test  = int(math.floor(n * test_ratio))
        n_valid = int(math.floor(n * valid_ratio))
        n_train = n - n_valid - n_test
        if min(n_train, n_valid, n_test) <= 0:
            raise ValueError("Ratios inválidos para la longitud de la serie.")
        return series[:n_train], series[n_train:n_train+n_valid], series[n_train+n_valid:]
    
    @staticmethod
    def _make_windows(arr:np.ndarray, seq_len:int):
        """
        Construye ventanas deslizantes many-to-one para horizon=1.

        ### Funcionalidad:
        - Genera muestras X e y a partir de una serie multivariada:
            - **X[i]** contiene `seq_len` pasos: `arr[i : i + seq_len]`
            - **y[i]** es el siguiente valor de Passengers:
              `arr[i + seq_len, 0]` (columna 0)
        - Produce tensores con forma:
            - X: (n_samples, seq_len, n_features)
            - y: (n_samples,)

        ### Parámetros:
        - **arr** (*np.ndarray*): Serie ya transformada/escalada con forma (N, n_features).
        - **seq_len** (*int*): Longitud de la ventana.

        ### Retorno:
        - (*tuple*): (X, y)
            - **X** (*np.ndarray*): (N - seq_len, seq_len, n_features) en float32
            - **y** (*np.ndarray*): (N - seq_len,) en float32

        ### Excepciones:
        - **ValueError**: Si `arr` es muy corto para `seq_len` (cuando N - seq_len <= 0).
        """
        limit = arr.shape[0] - seq_len
        if limit <= 0:
            raise ValueError(f"Serie muy corta para seq_len={seq_len}. len(arr)={len(arr)}")
        
        X = np.zeros((limit, seq_len, arr.shape[1]), dtype=np.float32) # (n_samples, seq_len, n_features)
        y = np.zeros((limit,), dtype=np.float32)
        
        for i in range(limit):
            X[i] = arr[i:i+seq_len, :]
            y[i] = arr[i+seq_len, 0]

        return X, y    

# --------- Prueba de la clase ---------
def main():
    datos = AirPassengersDataModuleSimple(
        data_path = "../data/02_datos_procesados/AirPassengers.csv",
        use_log   = True
    )
    train_dl, val_dl, test_ld, input_shape, scaler, use_log = datos.build()

if __name__ == "__main__":
    main()