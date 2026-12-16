"""Entrenamiento y evaluacion del clasificador de sentimiento.

Flujo de main():
    resenas_modelo.parquet -> quitar textos sin palabras -> split estratificado
    70/15/15 -> vocabulario SOLO con train -> codificar (N, L) -> fit() con
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau y class_weight ->
    curvas + diagnostico de overfitting -> metricas en test -> guardar
    (.keras + SavedModel) -> exportar JSON para la web.

Uso (desde la raiz del repo):
    python -m src.modelos.entrenamiento
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure  # sin pyplot: no abre ventanas

from src.modelos.arquitectura import ConfigModelo, construir_modelo
from src.modelos.exportacion import construir_exportacion, guardar_json
from src.procesamiento.texto import (
    ID_OOV, ID_PAD, marcar_negaciones, separar_palabras, tokenizar,
)

RUTA_DATOS: Path = Path("data/processed/resenas_modelo.parquet")
RUTA_SALIDA: Path = Path("modelos_guardados")
RUTA_WEB: Path = Path("web/modelo/modelo.json")
RUTA_CURVAS: Path = Path("docs/curvas_loss.png")
UMBRALES_BUSQUEDA: np.ndarray = np.round(np.linspace(0.05, 0.95, 91), 2)
NUM_CLASES: int = 2
TAM_FIGURA: tuple[float, float] = (11, 4)  # pulgadas (ancho, alto)
DPI_FIGURA: int = 110


@dataclass(frozen=True)
class ConfigEntrenamiento:
    """Hiperparametros de datos y entrenamiento."""

    longitud: int = 40
    tam_vocab: int = 5000
    frec_min: int = 2
    fracciones: tuple[float, float, float] = (0.70, 0.15, 0.15)
    semilla: int = 42
    tasa_aprendizaje: float = 1e-3
    epocas: int = 30
    tam_lote: int = 64
    paciencia_parada: int = 3
    paciencia_lr: int = 1
    factor_lr: float = 0.5
    lr_minima: float = 1e-5
    umbral: float = 0.5


# ---------- datos ----------

def fijar_semilla(semilla: int) -> None:
    """Fija semillas de Python, NumPy y TF y activa ops deterministas.

    Args:
        semilla: Semilla comun para todas las librerias.
    """
    keras.utils.set_random_seed(semilla)
    tf.config.experimental.enable_op_determinism()


def filtrar_textos_vacios(datos: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Quita reseñas sin ninguna palabra (solo numeros, emojis...).

    Con mask_zero darian una media 0/0 = NaN.

    Returns:
        (copia sin esas filas, numero de filas quitadas).
    """
    con_palabras = datos["texto"].map(lambda t: len(separar_palabras(str(t))) > 0)
    return datos.loc[con_palabras].reset_index(drop=True), int((~con_palabras).sum())


def dividir_estratificado(
    datos: pd.DataFrame, fracciones: tuple[float, float, float], semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide en train/val/test manteniendo la proporcion de cada etiqueta.

    Cada clase se baraja por separado y se corta en las fracciones dadas.

    Args:
        datos: Tabla con columna "etiqueta".
        fracciones: (train, val, test), deben sumar 1.
        semilla: Semilla del generador aleatorio.

    Returns:
        (train, val, test) sin filas en comun.

    Raises:
        ValueError: Si las fracciones no suman 1.
    """
    if not np.isclose(sum(fracciones), 1.0):
        raise ValueError("las fracciones deben sumar 1")
    rng = np.random.default_rng(semilla)
    partes: list[list[np.ndarray]] = [[], [], []]
    for _, grupo in datos.groupby("etiqueta"):
        indices = rng.permutation(grupo.index.to_numpy())
        corte_train = int(round(len(indices) * fracciones[0]))
        corte_val = corte_train + int(round(len(indices) * fracciones[1]))
        for parte, trozo in zip(partes, np.split(indices, [corte_train, corte_val])):
            parte.append(trozo)
    train, val, test = (
        datos.loc[np.concatenate(p)].reset_index(drop=True) for p in partes
    )
    return train, val, test


def construir_vocabulario(
    textos: Iterable[str], tam_max: int, frec_min: int
) -> dict[str, int]:
    """Vocabulario con las palabras mas frecuentes (llamar SOLO con train).

    Args:
        textos: Textos de entrenamiento.
        tam_max: Tamaño maximo total (incluye <pad> y <oov>).
        frec_min: Frecuencia minima para entrar.

    Returns:
        Diccionario palabra -> id con <pad>=0, <oov>=1 y el resto desde 2.
    """
    frecuencias = Counter(
        palabra for texto in textos for palabra in marcar_negaciones(separar_palabras(texto))
    )
    vocabulario = {"<pad>": ID_PAD, "<oov>": ID_OOV}
    for palabra, frecuencia in frecuencias.most_common(tam_max - len(vocabulario)):
        if frecuencia < frec_min:
            break
        vocabulario[palabra] = len(vocabulario)
    return vocabulario


def codificar(textos: Iterable[str], vocabulario: dict[str, int], longitud: int) -> np.ndarray:
    """Convierte textos en una matriz de ids.

    Returns:
        Array int32 de forma (N, L).
    """
    return np.array([tokenizar(t, vocabulario, longitud) for t in textos], dtype=np.int32)


def calcular_pesos_clase(etiquetas: np.ndarray) -> dict[int, float]:
    """Pesos equilibrados N / (2 * n_c) para compensar el desequilibrio.

    Args:
        etiquetas: Etiquetas 0/1 de forma (N,).

    Returns:
        {0: peso_negativa, 1: peso_positiva}.
    """
    cuentas = np.bincount(etiquetas, minlength=NUM_CLASES)
    return {c: float(len(etiquetas) / (NUM_CLASES * cuentas[c])) for c in range(NUM_CLASES)}


# ---------- entrenamiento ----------

def crear_callbacks(config: ConfigEntrenamiento, ruta_checkpoint: Path) -> list[keras.callbacks.Callback]:
    """EarlyStopping, ModelCheckpoint y ReduceLROnPlateau sobre val_loss.

    Args:
        config: Hiperparametros (paciencias, factor y lr minima).
        ruta_checkpoint: Fichero .keras donde se guarda el mejor modelo.

    Returns:
        Lista de 3 callbacks para fit().
    """
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.paciencia_parada, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            str(ruta_checkpoint), monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.factor_lr,
            patience=config.paciencia_lr, min_lr=config.lr_minima,
        ),
    ]


def entrenar(
    modelo: keras.Model,
    x_train: np.ndarray, y_train: np.ndarray,
    x_val: np.ndarray, y_val: np.ndarray,
    config: ConfigEntrenamiento, ruta_checkpoint: Path,
) -> keras.callbacks.History:
    """Compila y entrena con callbacks y class_weight.

    Args:
        modelo: Modelo sin compilar (N, L) -> (N, 1).
        x_train: Ids (N_train, L).
        y_train: Etiquetas (N_train,).
        x_val: Ids (N_val, L).
        y_val: Etiquetas (N_val,).
        config: Hiperparametros.
        ruta_checkpoint: Donde guarda ModelCheckpoint el mejor modelo (.keras).

    Returns:
        Historia del entrenamiento (loss, val_loss, accuracy, learning_rate...).
    """
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.tasa_aprendizaje),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    ruta_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return modelo.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=config.epocas,
        batch_size=config.tam_lote,
        class_weight=calcular_pesos_clase(y_train),
        callbacks=crear_callbacks(config, ruta_checkpoint),
        verbose=2,
    )


# ---------- evaluacion ----------

def dividir_seguro(numerador: float, denominador: float) -> float:
    """Division que devuelve 0 si el denominador es 0.

    Args:
        numerador: Dividendo.
        denominador: Divisor.

    Returns:
        numerador / denominador, o 0.0 si el divisor es 0.
    """
    return numerador / denominador if denominador else 0.0


def metricas_binarias(y_real: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Matriz de confusion y metricas por clase sin sklearn.

    Args:
        y_real: Etiquetas reales 0/1, forma (N,).
        y_pred: Etiquetas predichas 0/1, forma (N,).

    Returns:
        accuracy, f1_macro, por_clase (precision, recall, f1) y
        matriz [[TN, FP], [FN, TP]] (filas = real, columnas = predicho).
    """
    matriz = np.bincount(
        NUM_CLASES * y_real.astype(int) + y_pred.astype(int), minlength=NUM_CLASES**2
    ).reshape(NUM_CLASES, NUM_CLASES)
    por_clase = {}
    for clase in range(NUM_CLASES):
        acierto = matriz[clase, clase]
        precision = dividir_seguro(acierto, matriz[:, clase].sum())
        recall = dividir_seguro(acierto, matriz[clase, :].sum())
        f1 = dividir_seguro(2 * precision * recall, precision + recall)
        por_clase[clase] = {"precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": dividir_seguro(np.trace(matriz), matriz.sum()),
        "f1_macro": float(np.mean([m["f1"] for m in por_clase.values()])),
        "por_clase": por_clase,
        "matriz": matriz.tolist(),
    }


def evaluar(
    modelo: keras.Model, x: np.ndarray, y: np.ndarray, umbral: float
) -> dict[str, Any]:
    """Metricas del modelo sobre (x, y) con el umbral dado.

    Args:
        modelo: Modelo entrenado (N, L) -> (N, 1).
        x: Ids (N, L).
        y: Etiquetas 0/1 (N,).
        umbral: P(positiva) minima para predecir positiva.

    Returns:
        Salida de metricas_binarias.
    """
    probabilidades = modelo.predict(x, verbose=0)[:, 0]  # (N,)
    return metricas_binarias(y, (probabilidades >= umbral).astype(int))


def umbral_optimo(y: np.ndarray, probabilidades: np.ndarray) -> tuple[float, float]:
    """Umbral que maximiza el F1 macro (usar SOLO con validacion).

    Args:
        y: Etiquetas (N,).
        probabilidades: P(positiva) de forma (N,).

    Returns:
        (umbral, f1_macro con ese umbral).
    """
    f1s = [
        metricas_binarias(y, (probabilidades >= u).astype(int))["f1_macro"]
        for u in UMBRALES_BUSQUEDA
    ]
    mejor = int(np.argmax(f1s))
    return float(UMBRALES_BUSQUEDA[mejor]), float(f1s[mejor])


def diagnosticar_overfitting(historia: dict[str, list[float]]) -> dict[str, Any]:
    """Analiza train loss vs val loss.

    Args:
        historia: history.history de Keras (con "loss" y "val_loss").

    Returns:
        Epoca con menor val_loss (desde 1), brechas val-train y un texto.
    """
    loss = np.array(historia["loss"])
    val_loss = np.array(historia["val_loss"])
    mejor = int(np.argmin(val_loss))
    epocas_tras_minimo = len(val_loss) - 1 - mejor
    brecha_final = float(val_loss[-1] - loss[-1])
    if epocas_tras_minimo > 0 and val_loss[-1] > val_loss[mejor] and loss[-1] < loss[mejor]:
        texto = (
            f"val_loss minima en la epoca {mejor + 1}; despues subio durante "
            f"{epocas_tras_minimo} epoca(s) mientras train loss seguia bajando: "
            "inicio de sobreajuste. EarlyStopping restauro los pesos de la mejor epoca."
        )
    else:
        texto = (
            f"val_loss minima en la epoca {mejor + 1} sin subida posterior: "
            "no hay signos claros de sobreajuste."
        )
    return {
        "mejor_epoca": mejor + 1,
        "epocas_totales": len(val_loss),
        "val_loss_minima": float(val_loss[mejor]),
        "brecha_en_mejor_epoca": float(val_loss[mejor] - loss[mejor]),
        "brecha_final": brecha_final,
        "texto": texto,
    }


def guardar_curvas(historia: dict[str, list[float]], ruta: Path) -> None:
    """Guarda la grafica train/val de loss y accuracy, marcando la mejor epoca.

    Args:
        historia: history.history de Keras (loss, val_loss, accuracy, val_accuracy).
        ruta: Fichero PNG de destino.
    """
    epocas = np.arange(1, len(historia["loss"]) + 1)
    mejor = int(np.argmin(historia["val_loss"])) + 1
    figura = Figure(figsize=TAM_FIGURA)
    eje_loss, eje_acc = figura.subplots(1, 2)
    for eje, metrica, titulo in [(eje_loss, "loss", "Loss (binary crossentropy)"),
                                 (eje_acc, "accuracy", "Accuracy")]:
        eje.plot(epocas, historia[metrica], marker="o", label="train")
        eje.plot(epocas, historia[f"val_{metrica}"], marker="o", label="val")
        eje.axvline(mejor, color="grey", linestyle="--", label=f"mejor epoca ({mejor})")
        eje.set_title(titulo)
        eje.set_xlabel("epoca")
        eje.set_xticks(epocas)
        eje.legend()
    figura.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=DPI_FIGURA)


# ---------- orquestacion ----------

@dataclass
class Particiones:
    """Datos codificados listos para Keras: x (N, L) int y y (N,) int."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def leer_argumentos(argv: list[str] | None) -> argparse.Namespace:
    """Lee las rutas y el numero de epocas de la linea de comandos.

    Args:
        argv: Argumentos (None = sys.argv).

    Returns:
        Namespace con datos, salida, web, curvas y epocas.
    """
    parser = argparse.ArgumentParser(description="Entrena el clasificador de sentimiento")
    parser.add_argument("--datos", type=Path, default=RUTA_DATOS)
    parser.add_argument("--salida", type=Path, default=RUTA_SALIDA)
    parser.add_argument("--web", type=Path, default=RUTA_WEB)
    parser.add_argument("--curvas", type=Path, default=RUTA_CURVAS)
    parser.add_argument("--epocas", type=int, default=ConfigEntrenamiento.epocas)
    return parser.parse_args(argv)


def preparar_datos(
    datos: pd.DataFrame, config: ConfigEntrenamiento
) -> tuple[Particiones, dict[str, int], dict[str, int]]:
    """Division 70/15/15, vocabulario SOLO con train y codificacion.

    Args:
        datos: Dataset del modelo (columnas texto y etiqueta).
        config: Hiperparametros de datos.

    Returns:
        (particiones codificadas, vocabulario, recuento de filas por parte).
    """
    datos, vacios = filtrar_textos_vacios(datos)
    train, val, test = dividir_estratificado(datos, config.fracciones, config.semilla)
    vocabulario = construir_vocabulario(train["texto"], config.tam_vocab, config.frec_min)
    x_train, x_val, x_test = (
        codificar(parte["texto"], vocabulario, config.longitud) for parte in (train, val, test)
    )
    y_train, y_val, y_test = (parte["etiqueta"].to_numpy(dtype=int) for parte in (train, val, test))
    filas = {"textos_vacios_quitados": vacios, "train": len(train),
             "val": len(val), "test": len(test)}
    return Particiones(x_train, y_train, x_val, y_val, x_test, y_test), vocabulario, filas


def resumir_resultados(
    modelo: keras.Model,
    partes: Particiones,
    historia: dict[str, list[float]],
    config: ConfigEntrenamiento,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Metricas de test, umbral optimo en validacion y diagnostico.

    Args:
        modelo: Modelo ya entrenado.
        partes: Particiones codificadas.
        historia: history.history de Keras.
        config: Hiperparametros (se guardan en el resumen).
        extra: Datos ya calculados (filas, vocabulario).

    Returns:
        Diccionario que se guarda como metricas.json.
    """
    prob_val = modelo.predict(partes.x_val, verbose=0)[:, 0]  # (N_val,)
    umbral_val, f1_val = umbral_optimo(partes.y_val, prob_val)
    return {
        "config": asdict(config),
        **extra,
        "pesos_clase": calcular_pesos_clase(partes.y_train),
        "diagnostico": diagnosticar_overfitting(historia),
        "test_umbral_0_5": evaluar(modelo, partes.x_test, partes.y_test, config.umbral),
        "umbral_optimo_val": {
            "umbral": umbral_val, "f1_macro_val": f1_val,
            "test_con_ese_umbral": evaluar(modelo, partes.x_test, partes.y_test, umbral_val),
        },
        "historia": {k: [float(v) for v in vs] for k, vs in historia.items()},
    }


def guardar_artefactos(
    modelo: keras.Model, vocabulario: dict[str, int], resumen: dict[str, Any],
    carpeta: Path, ruta_web: Path,
) -> None:
    """Guarda .keras, SavedModel, vocabulario, metricas y el JSON de la web.

    Args:
        modelo: Modelo entrenado.
        vocabulario: Palabra -> id.
        resumen: Salida de resumir_resultados.
        carpeta: Carpeta de modelos_guardados.
        ruta_web: Destino del modelo.json para TF.js.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    modelo.save(carpeta / "modelo.keras")
    modelo.export(str(carpeta / "saved_model"), verbose=False)
    guardar_json(vocabulario, carpeta / "vocab.json")
    guardar_json(resumen, carpeta / "metricas.json")
    guardar_json(construir_exportacion(modelo, vocabulario), ruta_web)


def main(argv: list[str] | None = None) -> None:
    """Orquesta: datos -> entrenamiento -> evaluacion -> guardado y exportacion.

    Args:
        argv: Argumentos de linea de comandos (None = sys.argv).
    """
    args = leer_argumentos(argv)
    config = ConfigEntrenamiento(epocas=args.epocas)
    fijar_semilla(config.semilla)

    partes, vocabulario, filas = preparar_datos(pd.read_parquet(args.datos), config)
    modelo = construir_modelo(len(vocabulario), config.longitud, ConfigModelo())
    historia = entrenar(modelo, partes.x_train, partes.y_train, partes.x_val, partes.y_val,
                        config, args.salida / "mejor_checkpoint.keras").history
    guardar_curvas(historia, args.curvas)

    resumen = resumir_resultados(
        modelo, partes, historia, config, {"filas": filas, "vocabulario": len(vocabulario)}
    )
    guardar_artefactos(modelo, vocabulario, resumen, args.salida, args.web)
    print(json.dumps({k: resumen[k] for k in ("filas", "diagnostico", "test_umbral_0_5",
                                               "umbral_optimo_val")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
