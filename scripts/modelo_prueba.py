"""Crea un modelo Keras pequeño para probar la conversion a TF.js.

Arquitectura: Embedding -> GlobalAveragePooling1D -> Dense (sigmoid).
Entrada: (N, LONGITUD) enteros con ids de tokens. Salida: (N, 1) probabilidad.
"""

from pathlib import Path

import keras
import numpy as np

TAM_VOCAB: int = 1000
LONGITUD: int = 50
DIM_EMBEDDING: int = 16
RUTA_SALIDA: Path = Path("modelo_prueba.keras")
SEMILLA: int = 42


def crear_modelo() -> keras.Model:
    """Construye el modelo de prueba con la Functional API.

    Returns:
        Modelo compilado. Entrada (N, LONGITUD) int32, salida (N, 1) float32.
    """
    entrada = keras.Input(shape=(LONGITUD,), dtype="int32", name="tokens")
    x = keras.layers.Embedding(TAM_VOCAB, DIM_EMBEDDING)(entrada)
    x = keras.layers.GlobalAveragePooling1D()(x)
    salida = keras.layers.Dense(1, activation="sigmoid")(x)
    modelo = keras.Model(entrada, salida)
    modelo.compile(optimizer="adam", loss="binary_crossentropy")
    return modelo


def main() -> None:
    """Crea el modelo, lo prueba con datos aleatorios y lo guarda en .keras."""
    keras.utils.set_random_seed(SEMILLA)
    modelo = crear_modelo()
    # datos aleatorios solo para comprobar la forma de la salida
    x = np.random.randint(0, TAM_VOCAB, size=(2, LONGITUD))
    print("Salida:", modelo.predict(x, verbose=0).shape)
    modelo.save(RUTA_SALIDA)
    print(f"Guardado en {RUTA_SALIDA} (Keras {keras.__version__})")


if __name__ == "__main__":
    main()
