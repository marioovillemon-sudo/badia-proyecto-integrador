"""Tests del Modulo 2: arquitectura, entrenamiento, evaluacion y exportacion.

Todo con modelos y datos minusculos para que la suite tarde segundos.
"""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pytest

from src.modelos import entrenamiento as ent
from src.modelos import exportacion as exp
from src.modelos.arquitectura import ConfigModelo, construir_modelo

VOCAB = 50
LONGITUD = 10
CONFIG_PEQUENA = ConfigModelo(dim_embedding=4, unidades=4, dropout=0.2)
CONFIG_RAPIDA = ent.ConfigEntrenamiento(
    longitud=LONGITUD, tam_vocab=VOCAB, frec_min=1, epocas=2, tam_lote=16
)
PALABRAS_POS = ["bom", "otimo", "rapido", "recomendo", "lindo"]
PALABRAS_NEG = ["ruim", "pessimo", "atraso", "quebrado", "horrivel"]


def modelo_pequeno(semilla: int = 0) -> keras.Model:
    """Modelo diminuto con semilla fija: entrada (N, 10) -> salida (N, 1)."""
    keras.utils.set_random_seed(semilla)
    return construir_modelo(VOCAB, LONGITUD, CONFIG_PEQUENA)


def ids_aleatorios(n: int, semilla: int = 0) -> np.ndarray:
    """Ids (n, LONGITUD) con relleno a la derecha y al menos 1 token real."""
    rng = np.random.default_rng(semilla)
    ids = rng.integers(2, VOCAB, size=(n, LONGITUD))
    largos = rng.integers(1, LONGITUD + 1, size=n)
    ids[np.arange(LONGITUD) >= largos[:, None]] = 0  # broadcasting (n, L)
    return ids.astype(np.int32)


@pytest.fixture(scope="session")
def resenas_sinteticas_test() -> pd.DataFrame:
    """Reseñas de juguete SOLO para tests (no son datos del proyecto).

    80 positivas y 20 negativas (desequilibrio como Olist) + 2 sin palabras.
    """
    rng = np.random.default_rng(1)
    filas = []
    for etiqueta, palabras, n in [(1, PALABRAS_POS, 80), (0, PALABRAS_NEG, 20)]:
        for i in range(n):
            texto = " ".join(rng.choice(palabras, size=rng.integers(1, 6)))
            filas.append({"review_id": f"{etiqueta}-{i}", "texto": texto,
                          "review_score": 5 if etiqueta else 1, "estado": "SP",
                          "etiqueta": etiqueta})
    filas += [{"review_id": f"v{i}", "texto": t, "review_score": 5, "estado": "SP",
               "etiqueta": 1} for i, t in enumerate(["123", "!!!"])]
    return pd.DataFrame(filas)


# ---------- arquitectura ----------

@pytest.mark.parametrize("n", [1, 7, 32])
def test_salida_forma_rango_y_finita(n: int) -> None:
    # Arrange
    modelo = modelo_pequeno()
    # Act
    salida = modelo.predict(ids_aleatorios(n), verbose=0)
    # Assert
    assert salida.shape == (n, 1)
    assert np.isfinite(salida).all()
    assert ((salida >= 0) & (salida <= 1)).all()


def test_capas_esperadas() -> None:
    # Act
    modelo = modelo_pequeno()
    tipos = [type(c).__name__ for c in modelo.layers]
    # Assert
    assert tipos == ["InputLayer", "Embedding", "GlobalAveragePooling1D", "Dense",
                     "BatchNormalization", "Activation", "Dropout", "Dense"]
    assert modelo.get_layer("embedding").mask_zero


def test_mascara_ignora_relleno() -> None:
    # Arrange
    modelo = modelo_pequeno()
    x = ids_aleatorios(5)
    antes = modelo.predict(x, verbose=0)
    embedding = modelo.get_layer("embedding")
    pesos = embedding.get_weights()[0]
    pesos[0] = 100.0  # cambiar el vector del relleno (id 0)
    # Act
    embedding.set_weights([pesos])
    despues = modelo.predict(x, verbose=0)
    # Assert
    np.testing.assert_allclose(antes, despues, rtol=1e-6)


@pytest.mark.parametrize("vocab, longitud", [(2, 10), (50, 0)])
def test_construir_modelo_parametros_invalidos(vocab: int, longitud: int) -> None:
    with pytest.raises(ValueError):
        construir_modelo(vocab, longitud, CONFIG_PEQUENA)


def test_determinismo_pesos_iniciales() -> None:
    # Act
    pesos_a = modelo_pequeno(semilla=3).get_weights()
    pesos_b = modelo_pequeno(semilla=3).get_weights()
    pesos_c = modelo_pequeno(semilla=4).get_weights()
    # Assert
    for a, b in zip(pesos_a, pesos_b):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(pesos_a[0], pesos_c[0])


# ---------- datos ----------

def test_filtrar_textos_vacios(resenas_sinteticas_test: pd.DataFrame) -> None:
    # Act
    filtrado, quitados = ent.filtrar_textos_vacios(resenas_sinteticas_test)
    # Assert
    assert quitados == 2
    assert len(filtrado) == 100


def test_dividir_estratificado(resenas_sinteticas_test: pd.DataFrame) -> None:
    # Arrange
    datos, _ = ent.filtrar_textos_vacios(resenas_sinteticas_test)
    # Act
    train, val, test = ent.dividir_estratificado(datos, (0.7, 0.15, 0.15), semilla=42)
    otra_vez = ent.dividir_estratificado(datos, (0.7, 0.15, 0.15), semilla=42)
    # Assert
    ids = [set(p["review_id"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert set.union(*ids) == set(datos["review_id"])
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    for parte in (train, val, test):
        assert parte["etiqueta"].mean() == pytest.approx(0.8)  # proporcion 80/20
    pd.testing.assert_frame_equal(train, otra_vez[0])


def test_dividir_fracciones_invalidas(resenas_sinteticas_test: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sumar 1"):
        ent.dividir_estratificado(resenas_sinteticas_test, (0.7, 0.2, 0.2), semilla=1)


@pytest.mark.parametrize(
    "tam_max, frec_min, esperado",
    [
        (10, 1, {"<pad>": 0, "<oov>": 1, "bom": 2, "ruim": 3, "lindo": 4}),
        (10, 2, {"<pad>": 0, "<oov>": 1, "bom": 2, "ruim": 3}),
        (3, 1, {"<pad>": 0, "<oov>": 1, "bom": 2}),
    ],
)
def test_construir_vocabulario(tam_max: int, frec_min: int, esperado: dict[str, int]) -> None:
    # Arrange
    train = ["bom bom bom", "ruim ruim", "lindo"]
    # Act
    vocabulario = ent.construir_vocabulario(train, tam_max, frec_min)
    # Assert
    assert vocabulario == esperado


def test_vocabulario_incluye_palabras_negadas() -> None:
    # Act
    vocabulario = ent.construir_vocabulario(["sem problema", "nenhum problema"], 10, 2)
    # Assert: los dos negadores comparten el token "não_problema"
    assert vocabulario == {"<pad>": 0, "<oov>": 1, "não_problema": 2}


def test_vocabulario_sin_fuga_de_val() -> None:
    # Arrange: "quebrado" solo aparece en validacion
    train, val = ["bom produto"], ["quebrado"]
    vocabulario = ent.construir_vocabulario(train, 100, 1)
    # Act
    ids_val = ent.codificar(val, vocabulario, 3)
    # Assert
    assert "quebrado" not in vocabulario
    assert ids_val.tolist() == [[1, 0, 0]]  # <oov>, <pad>, <pad>


def test_codificar_forma_y_tipo() -> None:
    # Act
    x = ent.codificar(["bom", "", "bom bom bom bom"], {"bom": 2}, 3)
    # Assert
    assert x.shape == (3, 3)
    assert x.dtype == np.int32
    assert x.tolist() == [[2, 0, 0], [0, 0, 0], [2, 2, 2]]


@pytest.mark.parametrize(
    "etiquetas, esperado",
    [([1, 1, 1, 0], {0: 2.0, 1: 2 / 3}), ([0, 1], {0: 1.0, 1: 1.0})],
)
def test_calcular_pesos_clase(etiquetas: list[int], esperado: dict[int, float]) -> None:
    # Act
    pesos = ent.calcular_pesos_clase(np.array(etiquetas))
    # Assert
    assert pesos == pytest.approx(esperado)


# ---------- entrenamiento ----------

def entrenar_pequeno(tmp_path: Path, semilla: int = 0) -> tuple[keras.Model, dict[str, list[float]]]:
    """Entrena 2 epocas sobre datos aleatorios pequeños."""
    ent.fijar_semilla(semilla)
    modelo = construir_modelo(VOCAB, LONGITUD, CONFIG_PEQUENA)
    x = ids_aleatorios(64, semilla)
    y = (x[:, 0] % 2).astype(int)  # patron aprendible
    historia = ent.entrenar(modelo, x[:48], y[:48], x[48:], y[48:], CONFIG_RAPIDA,
                            tmp_path / "ckpt" / "mejor.keras")
    return modelo, historia.history


def test_entrenamiento_minimo(tmp_path: Path) -> None:
    # Act
    modelo, historia = entrenar_pequeno(tmp_path)
    # Assert
    assert (tmp_path / "ckpt" / "mejor.keras").exists()
    assert {"loss", "val_loss", "accuracy", "learning_rate"} <= set(historia)
    assert np.isfinite(historia["val_loss"]).all()
    for peso in modelo.get_weights():
        assert np.isfinite(peso).all()  # sin NaN ni Inf tras entrenar


def test_entrenamiento_determinista(tmp_path: Path) -> None:
    # Act
    modelo_a, historia_a = entrenar_pequeno(tmp_path / "a", semilla=5)
    modelo_b, historia_b = entrenar_pequeno(tmp_path / "b", semilla=5)
    # Assert
    assert historia_a["loss"] == historia_b["loss"]
    for a, b in zip(modelo_a.get_weights(), modelo_b.get_weights()):
        np.testing.assert_array_equal(a, b)


# ---------- evaluacion ----------

def test_metricas_binarias_caso_a_mano() -> None:
    # Arrange: TN=2, FP=1, FN=1, TP=4
    y_real = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 1, 1, 1])
    # Act
    m = ent.metricas_binarias(y_real, y_pred)
    # Assert
    assert m["matriz"] == [[2, 1], [1, 4]]
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["por_clase"][1]["precision"] == pytest.approx(4 / 5)
    assert m["por_clase"][0]["recall"] == pytest.approx(2 / 3)
    assert m["por_clase"][0]["f1"] == pytest.approx(2 / 3)
    assert m["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_metricas_siempre_misma_clase_sin_division_por_cero() -> None:
    # Act
    m = ent.metricas_binarias(np.array([0, 1, 1]), np.array([1, 1, 1]))
    # Assert
    assert m["por_clase"][0] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert m["matriz"] == [[0, 1], [0, 2]]


def test_evaluar_y_umbral_optimo() -> None:
    # Arrange
    modelo = modelo_pequeno()
    x = ids_aleatorios(20)
    y = np.array([0, 1] * 10)
    # Act
    m = ent.evaluar(modelo, x, y, umbral=0.5)
    umbral, f1 = ent.umbral_optimo(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.35, 0.9]))
    # Assert
    assert np.array(m["matriz"]).sum() == 20
    assert 0.3 < umbral <= 0.35
    assert f1 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "val_loss, sobreajuste",
    [([0.5, 0.4, 0.45, 0.5], True), ([0.5, 0.4, 0.3], False)],
)
def test_diagnosticar_overfitting(val_loss: list[float], sobreajuste: bool) -> None:
    # Arrange
    historia = {"loss": [0.5, 0.35, 0.25, 0.15][: len(val_loss)], "val_loss": val_loss}
    # Act
    diagnostico = ent.diagnosticar_overfitting(historia)
    # Assert
    assert diagnostico["mejor_epoca"] == int(np.argmin(val_loss)) + 1
    assert ("sobreajuste" in diagnostico["texto"] and "no hay" not in diagnostico["texto"]) is sobreajuste


def test_guardar_curvas(tmp_path: Path) -> None:
    # Arrange
    historia = {"loss": [0.5, 0.3], "val_loss": [0.4, 0.35],
                "accuracy": [0.7, 0.8], "val_accuracy": [0.75, 0.78]}
    ruta = tmp_path / "docs" / "curvas.png"
    # Act
    ent.guardar_curvas(historia, ruta)
    # Assert
    assert ruta.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------- exportacion ----------

def test_exportacion_describe_capas_y_pesos() -> None:
    # Arrange
    modelo = modelo_pequeno()
    vocabulario = {"<pad>": 0, "<oov>": 1, "bom": 2}
    # Act
    datos = exp.construir_exportacion(modelo, vocabulario, ["bom", ""])
    # Assert
    arq = datos["arquitectura"]
    assert (arq["vocab_size"], arq["longitud"], arq["mask_zero"]) == (VOCAB, LONGITUD, True)
    assert [c["tipo"] for c in arq["capas"]] == [
        "embedding", "media_global", "dense", "batchnorm", "activacion", "dropout", "dense"]
    batchnorm = arq["capas"][3]["pesos"]
    assert list(batchnorm) == ["gamma", "beta", "moving_mean", "moving_variance"]
    assert batchnorm["gamma"]["shape"] == [CONFIG_PEQUENA.unidades]
    assert arq["capas"][6]["activacion"] == "sigmoid"
    # texto vacio con mascara -> NaN en Keras -> None en JSON
    assert datos["prueba"][1]["prediccion_python"] is None
    assert 0 <= datos["prueba"][0]["prediccion_python"] <= 1
    # las listas de negacion viajan en el JSON para que la web use las mismas
    assert datos["negacion"]["prefijo"] == "não_"
    assert "nenhum" in datos["negacion"]["negadores"]
    assert "é" in datos["negacion"]["puente"]


def test_exportacion_capa_no_soportada() -> None:
    # Arrange
    entrada = keras.Input(shape=(LONGITUD,), dtype="int32")
    x = keras.layers.Embedding(VOCAB, 4)(entrada)
    x = keras.layers.Flatten()(x)
    modelo = keras.Model(entrada, keras.layers.Dense(1)(x))
    # Act / Assert
    with pytest.raises(ValueError, match="Flatten"):
        exp.extraer_arquitectura(modelo)


def test_exportacion_sin_embedding() -> None:
    # Arrange
    entrada = keras.Input(shape=(3,))
    modelo = keras.Model(entrada, keras.layers.Dense(1)(entrada))
    # Act / Assert
    with pytest.raises(ValueError, match="Embedding"):
        exp.buscar_embedding(modelo)


def test_exportacion_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    modelo = modelo_pequeno()
    modelo.save(tmp_path / "m.keras")
    (tmp_path / "vocab.json").write_text(json.dumps({"<pad>": 0, "<oov>": 1, "bom": 2}))
    salida = tmp_path / "web" / "modelo.json"
    # Act
    exp.main(["--modelo", str(tmp_path / "m.keras"), "--vocab", str(tmp_path / "vocab.json"),
              "--salida", str(salida)])
    # Assert
    datos = json.loads(salida.read_text(encoding="utf-8"))
    assert len(datos["prueba"]) == len(exp.TEXTOS_PRUEBA)
    assert "Guardado" in capsys.readouterr().out


# ---------- flujo completo ----------

def test_main_entrena_guarda_y_exporta(
    tmp_path: Path, resenas_sinteticas_test: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    ruta_datos = tmp_path / "resenas_modelo.parquet"
    resenas_sinteticas_test.to_parquet(ruta_datos, index=False)
    salida, web, curvas = tmp_path / "modelos", tmp_path / "web.json", tmp_path / "curvas.png"
    # Act
    ent.main(["--datos", str(ruta_datos), "--salida", str(salida), "--web", str(web),
              "--curvas", str(curvas), "--epocas", "1"])
    # Assert
    for fichero in ("modelo.keras", "vocab.json", "metricas.json", "saved_model/saved_model.pb"):
        assert (salida / fichero).exists(), fichero
    assert curvas.exists() and web.exists()
    metricas = json.loads((salida / "metricas.json").read_text(encoding="utf-8"))
    assert metricas["filas"]["textos_vacios_quitados"] == 2
    assert np.array(metricas["test_umbral_0_5"]["matriz"]).sum() == metricas["filas"]["test"]
    recargado = keras.models.load_model(salida / "modelo.keras")
    assert recargado.output_shape == (None, 1)
    assert "diagnostico" in capsys.readouterr().out
