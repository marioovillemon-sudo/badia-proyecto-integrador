"""Arquitectura del clasificador de sentimiento (Keras 3, Functional API).

    Input (N, L) int32
     -> Embedding(V, E, mask_zero=True)      (N, L, E)
     -> GlobalAveragePooling1D               (N, E)   media solo de tokens reales
     -> Dense(U) -> BatchNorm -> ReLU         (N, U)
     -> Dropout(p)                            (N, U)
     -> Dense(1, sigmoid)                     (N, 1)   P(reseña positiva)

Todas las capas tienen equivalente en TF.js (ver src/modelos/exportacion.py).
"""

from dataclasses import dataclass

import keras


@dataclass(frozen=True)
class ConfigModelo:
    """Hiperparametros de la red."""

    dim_embedding: int = 32
    unidades: int = 16
    dropout: float = 0.3


def construir_modelo(
    vocab_size: int, longitud: int, config: ConfigModelo = ConfigModelo()
) -> keras.Model:
    """Construye el clasificador binario con la Functional API.

    Args:
        vocab_size: Tamaño del vocabulario V (incluye <pad>=0 y <oov>=1).
        longitud: Longitud L de las secuencias de entrada.
        config: Hiperparametros de la red.

    Returns:
        Modelo sin compilar. Entrada (N, L) int32 -> salida (N, 1) float32 en [0, 1].

    Raises:
        ValueError: Si vocab_size < 3 o longitud < 1.
    """
    if vocab_size < 3 or longitud < 1:
        raise ValueError("vocab_size debe ser >= 3 y longitud >= 1")
    entrada = keras.Input(shape=(longitud,), dtype="int32", name="tokens")
    x = keras.layers.Embedding(
        vocab_size, config.dim_embedding, mask_zero=True, name="embedding"
    )(entrada)  # (N, L, E)
    x = keras.layers.GlobalAveragePooling1D(name="media")(x)  # (N, E)
    x = keras.layers.Dense(config.unidades, name="densa")(x)  # (N, U)
    x = keras.layers.BatchNormalization(name="batchnorm")(x)
    x = keras.layers.Activation("relu", name="relu")(x)
    x = keras.layers.Dropout(config.dropout, name="dropout")(x)
    salida = keras.layers.Dense(1, activation="sigmoid", name="salida")(x)  # (N, 1)
    return keras.Model(entrada, salida, name="sentimiento")
