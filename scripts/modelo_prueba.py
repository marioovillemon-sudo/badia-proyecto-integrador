"""Crea dos modelos Keras pequeños para probar la exportacion a la web.

Arquitectura: Embedding -> GlobalAveragePooling1D -> Dense (sigmoid).
Entrada: (N, LONGITUD) enteros con ids de tokens. Salida: (N, 1) probabilidad.
Se guarda una version sin mascara y otra con mask_zero=True, mas un
vocabulario pequeño de prueba.
"""

import json
from pathlib import Path

import keras
import numpy as np

TAM_VOCAB: int = 1000
LONGITUD: int = 50
DIM_EMBEDDING: int = 16
SEMILLA: int = 42
RUTA_VOCAB: Path = Path("vocab_prueba.json")
# palabras de ejemplo (portugues, como las reseñas de Olist)
PALABRAS_PRUEBA: list[str] = [
    "produto", "muito", "bom", "chegou", "rápido", "bem", "embalado",
    "ruim", "atraso", "não", "recomendo", "péssimo", "à", "entrega",
]


def crear_modelo(mask_zero: bool) -> keras.Model:
    """Construye el modelo de prueba con la Functional API.

    Args:
        mask_zero: Si True, el id 0 (padding) se enmascara en la media.

    Returns:
        Modelo compilado. Entrada (N, LONGITUD) int32, salida (N, 1) float32.
    """
    entrada = keras.Input(shape=(LONGITUD,), dtype="int32", name="tokens")
    # init normal con stddev 1 para que la mascara cambie la salida de forma visible
    x = keras.layers.Embedding(
        TAM_VOCAB, DIM_EMBEDDING, mask_zero=mask_zero,
        embeddings_initializer=keras.initializers.RandomNormal(stddev=1.0),
    )(entrada)
    x = keras.layers.GlobalAveragePooling1D()(x)
    salida = keras.layers.Dense(1, activation="sigmoid")(x)
    modelo = keras.Model(entrada, salida)
    modelo.compile(optimizer="adam", loss="binary_crossentropy")
    return modelo


def crear_vocabulario(palabras: list[str]) -> dict[str, int]:
    """Crea el vocabulario reservando 0 para padding y 1 para OOV.

    Args:
        palabras: Palabras a incluir, en orden.

    Returns:
        Diccionario palabra -> id.
    """
    vocab = {"<pad>": 0, "<oov>": 1}
    for i, palabra in enumerate(palabras, start=2):
        vocab[palabra] = i
    return vocab


def main() -> None:
    """Crea y guarda los dos modelos y el vocabulario de prueba."""
    for mask_zero in (False, True):
        keras.utils.set_random_seed(SEMILLA)
        modelo = crear_modelo(mask_zero)
        x = np.random.randint(0, TAM_VOCAB, size=(2, LONGITUD))
        assert modelo.predict(x, verbose=0).shape == (2, 1)
        ruta = Path(f"modelo_prueba{'_mask' if mask_zero else ''}.keras")
        modelo.save(ruta)
        print(f"Guardado {ruta} (mask_zero={mask_zero})")

    RUTA_VOCAB.write_text(
        json.dumps(crear_vocabulario(PALABRAS_PRUEBA), ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Guardado {RUTA_VOCAB}")


if __name__ == "__main__":
    main()
