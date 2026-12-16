"""Tests del analisis exploratorio y la PCA (src/procesamiento/analisis.py)."""

import numpy as np
import pandas as pd
import pytest

from src.procesamiento import analisis
from src.procesamiento import etl_pipeline as etl


@pytest.fixture
def datos_mini(tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame) -> pd.DataFrame:
    """Tabla `datos` del ETL sobre las mini-tablas (4 reseñas)."""
    return etl.ejecutar_etl(tablas_mini, meteo_mini).datos


# ---------- PCA ----------

def test_pca_svd_formas_y_varianza() -> None:
    # Arrange
    rng = np.random.default_rng(42)
    matriz = rng.normal(size=(100, 6))
    # Act
    proyeccion, componentes, varianza = analisis.pca_svd(matriz, k=2)
    # Assert
    assert proyeccion.shape == (100, 2)
    assert componentes.shape == (2, 6)
    assert varianza.shape == (6,)
    assert np.isfinite(proyeccion).all()
    assert varianza.sum() == pytest.approx(1.0)
    assert np.all(np.diff(varianza) <= 0)  # ordenada de mayor a menor


def test_pca_svd_coincide_con_autovalores() -> None:
    # Arrange
    rng = np.random.default_rng(7)
    matriz = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
    # Act
    _, _, varianza = analisis.pca_svd(matriz, k=4)
    # Assert: misma varianza explicada via autovalores de la covarianza
    autovalores = np.linalg.eigvalsh(np.cov(analisis.estandarizar(matriz), rowvar=False))[::-1]
    np.testing.assert_allclose(varianza, autovalores / autovalores.sum())


def test_pca_svd_determinista() -> None:
    # Arrange
    matriz = np.random.default_rng(3).normal(size=(50, 3))
    # Act / Assert
    for a, b in zip(analisis.pca_svd(matriz, 2), analisis.pca_svd(matriz, 2)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("k", [0, 7])
def test_pca_svd_k_invalido(k: int) -> None:
    with pytest.raises(ValueError, match="k debe"):
        analisis.pca_svd(np.ones((5, 6)) + np.arange(6), k)


def test_estandarizar_columna_constante() -> None:
    # Arrange
    matriz = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    # Act / Assert
    with pytest.raises(ValueError, match="constantes"):
        analisis.estandarizar(matriz)


def test_entrega_fuera_de_rango_meteo_se_descarta_en_pca(
    tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame
) -> None:
    # Arrange: la meteo empieza el 2016-12-31, asi la lluvia_7d del pedido 1
    # (entregado el 2017-01-05) no tiene 7 dias previos
    meteo = meteo_mini.loc[meteo_mini["fecha"] >= "2016-12-31"]
    pedidos, _ = etl.limpiar_pedidos(tablas_mini["pedidos"], tablas_mini["clientes"])
    resenas, _, _ = etl.limpiar_resenas(tablas_mini["resenas"])
    datos = etl.unir_tablas(resenas, pedidos, etl.agregar_items(tablas_mini["items"]))
    # Act
    con_meteo = etl.anadir_meteo(datos, etl.preparar_meteo(meteo))
    matriz, descartadas = analisis.matriz_pca(con_meteo)
    # Assert
    fuera = con_meteo["entregado"] & con_meteo["lluvia_7d"].isna()
    assert fuera.sum() == 1
    assert descartadas == 1
    assert matriz.shape == (1, len(analisis.COLUMNAS_PCA))
    assert np.isfinite(matriz).all()


# ---------- tablas con groupby ----------

@pytest.mark.parametrize(
    "valores, esperado",
    [([True, True, False, False], 50.0), ([False, False], 0.0), ([True], 100.0)],
)
def test_porcentaje(valores: list[bool], esperado: float) -> None:
    assert analisis.porcentaje(pd.Series(valores)) == pytest.approx(esperado)


def test_marcar_negativas_y_retraso_no_modifica_entrada() -> None:
    # Arrange
    datos = pd.DataFrame({"review_score": [1, 2, 3, 5], "dias_retraso": [-2.0, 0.0, 4.0, np.nan]})
    original = datos.copy()
    # Act
    tabla = analisis.marcar_negativas_y_retraso(datos)
    # Assert
    assert tabla["negativa"].tolist() == [True, True, False, False]   # <= 2
    assert tabla["con_retraso"].tolist() == [False, False, True, False]  # NaN no es retraso
    pd.testing.assert_frame_equal(datos, original)


def test_analisis_retraso(datos_mini: pd.DataFrame) -> None:
    # Act
    tabla = analisis.analisis_retraso(analisis.marcar_negativas_y_retraso(datos_mini))
    # Assert: pedido 1 a tiempo (nota 5) y pedido 2 con 10 dias de retraso (nota 1)
    assert tabla.loc["a tiempo", "puntuacion_media"] == 5
    assert tabla.loc["8-14 dias", "pct_negativas"] == 100
    assert tabla["pedidos"].sum() == 2  # los no entregados no tienen clase


def test_analisis_estado_y_entrega(datos_mini: pd.DataFrame) -> None:
    # Arrange
    tabla = analisis.marcar_negativas_y_retraso(datos_mini)
    # Act
    por_estado = analisis.analisis_estado(tabla)
    por_entrega = analisis.analisis_entrega(tabla)
    # Assert
    assert por_estado.index[0] == "SP"  # ordenado por pedidos
    assert por_estado["pedidos"].sum() == len(datos_mini)
    assert por_entrega.loc[False, "pedidos"] == 2
    assert por_entrega.loc[True, "puntuacion_media"] == 3  # (5 + 1) / 2


def test_analisis_lluvia_solo_entregados(datos_mini: pd.DataFrame) -> None:
    # Act
    tabla = analisis.analisis_lluvia(analisis.marcar_negativas_y_retraso(datos_mini), cuartiles=2)
    # Assert
    assert tabla["pedidos"].sum() == 2
    assert len(tabla) == 2


def test_tablas_analisis_claves_y_formas(datos_mini: pd.DataFrame) -> None:
    # Act
    tablas = analisis.tablas_analisis(datos_mini)
    # Assert
    assert list(tablas) == [
        "puntuacion_por_retraso", "retraso_por_lluvia_7d", "por_estado", "entregado_vs_no",
        "correlacion_spearman", "pca_varianza", "pca_pesos",
    ]
    f = len(analisis.COLUMNAS_PCA)
    assert tablas["pca_pesos"].shape == (f, analisis.COMPONENTES_PCA)
    n = len(analisis.matriz_pca(datos_mini)[0])
    assert tablas["pca_varianza"].shape == (min(n, f), 2)  # SVD reducida
    assert tablas["correlacion_spearman"].shape == (len(analisis.CORRELACION),) * 2
