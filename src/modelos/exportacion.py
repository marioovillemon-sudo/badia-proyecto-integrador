"""Exporta un modelo Keras a un JSON que web/app.js reconstruye con TF.js.

No usa la libreria tensorflowjs (no funciona en Windows nativo ni en Colab
con TF 2.22). El JSON lleva:
    - arquitectura: vocab_size, longitud, mask_zero y la lista de capas en
      orden, cada una con sus pesos por nombre (kernel, gamma...);
    - vocabulario;
    - prueba: textos con la prediccion de Python, para comparar con el navegador.

Los pesos van por capa y por nombre (no como lista global) para que el orden
de BatchNorm (gamma, beta, moving_mean, moving_variance) no dependa de como
cada libreria ordena las variables.

Uso (desde la raiz del repo):
    python -m src.modelos.exportacion --modelo m.keras --vocab vocab.json --salida web/modelo/x.json
"""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import keras
import numpy as np

from src.procesamiento.texto import (
    NEGADORES, PALABRAS_PUENTE, PREFIJO_NEGACION, tokenizar,
)

TEXTOS_PRUEBA: list[str] = [
    "Produto muito bom, chegou rápido e bem embalado. Recomendo à todos!",
    "Péssimo, não recebi o produto e ninguém responde.",
    "bom",
    "xyzabc",  # solo palabras fuera del vocabulario
    "",
    "constructor",  # propiedad heredada de los objetos JS: debe salir desconocida
    "Não é ruim",
    "Nada de ruim, recomendo",
    "Não tive nenhum problema",
]


def buscar_embedding(modelo: keras.Model) -> keras.layers.Embedding:
    """Devuelve la capa Embedding del modelo.

    Args:
        modelo: Modelo Keras construido.

    Returns:
        La primera capa Embedding.

    Raises:
        ValueError: Si el modelo no tiene capa Embedding.
    """
    for capa in modelo.layers:
        if isinstance(capa, keras.layers.Embedding):
            return capa
    raise ValueError("El modelo no tiene capa Embedding")


def pesos_capa(capa: keras.layers.Layer) -> dict[str, dict[str, Any]]:
    """Pesos de una capa por nombre, como listas planas con su forma.

    Args:
        capa: Capa Keras (p. ej. Embedding con pesos (V, D)).

    Returns:
        Diccionario nombre -> {"shape": [...], "valores": [...]}.
    """
    return {
        variable.name: {
            "shape": list(variable.shape),
            "valores": np.asarray(variable.numpy(), dtype=np.float32).ravel().tolist(),
        }
        for variable in capa.weights
    }


def describir_capa(capa: keras.layers.Layer) -> dict[str, Any]:
    """Traduce una capa Keras a la descripcion que entiende app.js.

    Args:
        capa: Capa Keras del modelo.

    Returns:
        {"tipo": ..., parametros de la capa, "pesos": pesos_capa(capa)}.

    Raises:
        ValueError: Si la capa no tiene equivalente soportado en la web.
    """
    descripcion: dict[str, Any]
    if isinstance(capa, keras.layers.Embedding):
        descripcion = {"tipo": "embedding", "entrada": capa.input_dim, "salida": capa.output_dim}
    elif isinstance(capa, keras.layers.GlobalAveragePooling1D):
        descripcion = {"tipo": "media_global"}
    elif isinstance(capa, keras.layers.Dense):
        descripcion = {"tipo": "dense", "unidades": capa.units,
                       "activacion": capa.get_config()["activation"]}
    elif isinstance(capa, keras.layers.BatchNormalization):
        descripcion = {"tipo": "batchnorm", "epsilon": float(capa.epsilon)}
    elif isinstance(capa, keras.layers.Activation):
        descripcion = {"tipo": "activacion", "funcion": capa.get_config()["activation"]}
    elif isinstance(capa, keras.layers.Dropout):
        descripcion = {"tipo": "dropout", "tasa": float(capa.rate)}
    else:
        raise ValueError(f"capa no soportada en la web: {type(capa).__name__}")
    if capa.weights:
        descripcion["pesos"] = pesos_capa(capa)
    return descripcion


def extraer_arquitectura(modelo: keras.Model) -> dict[str, Any]:
    """Hiperparametros y capas (en orden) que necesita la web.

    Args:
        modelo: Modelo Keras con entrada (N, L).

    Returns:
        Diccionario con vocab_size, longitud, mask_zero y capas.
    """
    embedding = buscar_embedding(modelo)
    capas = [
        describir_capa(capa) for capa in modelo.layers
        if not isinstance(capa, keras.layers.InputLayer)
    ]
    return {
        "vocab_size": int(embedding.input_dim),
        "longitud": int(modelo.input_shape[1]),
        "mask_zero": bool(embedding.mask_zero),
        "capas": capas,
    }


def predicciones_referencia(
    modelo: keras.Model, vocabulario: dict[str, int], longitud: int, textos: list[str]
) -> list[dict[str, Any]]:
    """Calcula en Python la prediccion de cada texto de prueba.

    Con mask_zero y 0 tokens Keras da NaN (0/0); se guarda como None
    porque JSON no admite NaN.

    Returns:
        Lista con texto, ids (L,) y prediccion_python de cada texto.
    """
    ids = np.array([tokenizar(t, vocabulario, longitud) for t in textos], dtype=np.int32)  # (N, L)
    predicciones = modelo.predict(ids, verbose=0)[:, 0]  # (N,)
    return [
        {
            "texto": texto,
            "ids": fila.tolist(),
            "prediccion_python": float(pred) if np.isfinite(pred) else None,
        }
        for texto, fila, pred in zip(textos, ids, predicciones)
    ]


def construir_exportacion(
    modelo: keras.Model, vocabulario: dict[str, int], textos: list[str] = TEXTOS_PRUEBA
) -> dict[str, Any]:
    """Arma el diccionario completo que se guarda como JSON (sin I/O).

    Args:
        modelo: Modelo Keras entrenado.
        vocabulario: Palabra -> id (0 = <pad>, 1 = <oov>).
        textos: Textos con prediccion de referencia para comparar en la web.

    Returns:
        {"arquitectura", "vocabulario", "negacion", "prueba"}.
    """
    arquitectura = extraer_arquitectura(modelo)
    return {
        "arquitectura": arquitectura,
        "vocabulario": vocabulario,
        "negacion": {
            "prefijo": PREFIJO_NEGACION,
            "negadores": sorted(NEGADORES),  # ordenado: el JSON sale siempre igual
            "puente": sorted(PALABRAS_PUENTE),
        },
        "prueba": predicciones_referencia(modelo, vocabulario, arquitectura["longitud"], textos),
    }


def guardar_json(datos: Mapping[str, Any], ruta: Path) -> None:
    """Escribe el JSON creando la carpeta si falta.

    Args:
        datos: Diccionario serializable a JSON.
        ruta: Fichero de destino.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Exporta un .keras y su vocabulario a JSON para la web.

    Args:
        argv: Argumentos de linea de comandos (None = sys.argv).
    """
    parser = argparse.ArgumentParser(description="Exporta un modelo Keras para TF.js")
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--salida", type=Path, default=Path("web/modelo/modelo.json"))
    args = parser.parse_args(argv)

    modelo = keras.models.load_model(args.modelo)
    vocabulario = json.loads(args.vocab.read_text(encoding="utf-8"))
    datos = construir_exportacion(modelo, vocabulario)
    guardar_json(datos, args.salida)
    for fila in datos["prueba"]:
        print(f"{fila['prediccion_python']}  <- {fila['texto']!r}")
    print(f"Guardado {args.salida}")


if __name__ == "__main__":
    main()
