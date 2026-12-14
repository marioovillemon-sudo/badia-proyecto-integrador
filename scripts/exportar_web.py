"""Exporta un modelo Keras a un JSON que la web reconstruye con TF.js.

No usa la libreria tensorflowjs (no funciona en Windows nativo ni en Colab
con TF 2.22). Se guardan arquitectura, pesos, vocabulario y unas
predicciones de referencia para comparar Python con el navegador.

Uso (desde la raiz del repo):
    python -m scripts.exportar_web --modelo modelo.keras --vocab vocab.json \
        --salida web/modelo/modelo.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

import keras
import numpy as np

from src.procesamiento.texto import tokenizar

TEXTOS_PRUEBA: list[str] = [
    "Produto muito bom, chegou rápido e bem embalado. Recomendo à todos!",
    "bom",
    "",
]


def buscar_embedding(modelo: keras.Model) -> keras.layers.Embedding:
    """Devuelve la capa Embedding del modelo.

    Raises:
        ValueError: Si el modelo no tiene capa Embedding.
    """
    for capa in modelo.layers:
        if isinstance(capa, keras.layers.Embedding):
            return capa
    raise ValueError("El modelo no tiene capa Embedding")


def extraer_arquitectura(modelo: keras.Model) -> dict[str, Any]:
    """Lee los hiperparametros que necesita la web para reconstruir la red.

    Args:
        modelo: Modelo Keras con entrada (N, L).

    Returns:
        Diccionario con vocab_size, embedding_dim, longitud y mask_zero.
    """
    emb = buscar_embedding(modelo)
    return {
        "vocab_size": int(emb.input_dim),
        "embedding_dim": int(emb.output_dim),
        "longitud": int(modelo.input_shape[1]),
        "mask_zero": bool(emb.mask_zero),
    }


def extraer_pesos(modelo: keras.Model) -> list[dict[str, Any]]:
    """Convierte los pesos a listas planas con su forma.

    El orden es el de model.get_weights(), que coincide con el de
    model.getWeights() en TF.js para la misma arquitectura.

    Args:
        modelo: Modelo Keras entrenado.

    Returns:
        Lista de diccionarios con nombre, shape y valores (lista plana float).
    """
    pesos = []
    for variable, valores in zip(modelo.weights, modelo.get_weights()):
        pesos.append({
            "nombre": variable.path,
            "shape": list(valores.shape),
            "valores": valores.astype(np.float32).ravel().tolist(),
        })
    return pesos


def predicciones_referencia(
    modelo: keras.Model, vocabulario: dict[str, int], longitud: int
) -> list[dict[str, Any]]:
    """Calcula en Python la prediccion de los textos de prueba.

    Returns:
        Lista con texto, ids (L,) y prediccion_python de cada texto.
    """
    resultados = []
    for texto in TEXTOS_PRUEBA:
        ids = tokenizar(texto, vocabulario, longitud)
        x = np.array([ids], dtype=np.int32)  # (1, L)
        pred = float(modelo.predict(x, verbose=0)[0, 0])
        # con mask_zero y texto vacio la media es 0/0 = NaN (JSON no admite NaN)
        valor = pred if np.isfinite(pred) else None
        resultados.append({"texto": texto, "ids": ids, "prediccion_python": valor})
        print(f"{pred:.8f}  <- {texto!r}")
    return resultados


def main() -> None:
    """Lee argumentos, exporta el modelo y guarda el JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--salida", type=Path, default=Path("web/modelo/modelo.json"))
    args = parser.parse_args()

    modelo = keras.models.load_model(args.modelo)
    vocabulario = json.loads(args.vocab.read_text(encoding="utf-8"))
    arquitectura = extraer_arquitectura(modelo)
    print(f"Arquitectura: {arquitectura}")

    datos = {
        "arquitectura": arquitectura,
        "pesos": extraer_pesos(modelo),
        "vocabulario": vocabulario,
        "prueba": predicciones_referencia(modelo, vocabulario, arquitectura["longitud"]),
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado {args.salida}")


if __name__ == "__main__":
    main()
