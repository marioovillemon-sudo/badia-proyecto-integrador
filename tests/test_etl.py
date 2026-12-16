"""Tests del ETL con mini-tablas que imitan las columnas reales de Olist."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.procesamiento import analisis
from src.procesamiento import etl_pipeline as etl
from tests.conftest import oid


# ---------- centroides ----------

@pytest.mark.parametrize(
    "latitud, longitud, dentro",
    [
        (-23.5, -46.6, True),   # Sao Paulo
        (-34.0, -74.0, True),   # esquina (limite incluido)
        (48.8, 2.3, False),     # Paris
        (-23.5, -30.0, False),  # en el Atlantico
        (None, -46.6, False),   # nulo
    ],
)
def test_filtrar_dentro_de_brasil(latitud: float | None, longitud: float, dentro: bool) -> None:
    # Arrange
    geo = pd.DataFrame({"geolocation_lat": [latitud], "geolocation_lng": [longitud]})
    # Act
    filtrado = etl.filtrar_dentro_de_brasil(geo)
    # Assert
    assert (len(filtrado) == 1) is dentro


def test_centroides_descarta_fuera_y_usa_mediana(csv_olist: dict[str, Path]) -> None:
    # Arrange
    geo = pd.read_csv(csv_olist["geo"])
    clientes = pd.read_csv(csv_olist["clientes"])
    # Act
    ubicaciones = etl.centroides_por_estado(geo, clientes)
    # Assert
    por_estado = {u.estado: u for u in ubicaciones}
    assert sorted(por_estado) == ["RJ", "SP"]
    # SP: Paris descartado, mediana de -23.5 y -23.7
    assert por_estado["SP"].latitud == pytest.approx(-23.6)
    assert por_estado["SP"].longitud == pytest.approx(-46.7)
    assert por_estado["RJ"].latitud == pytest.approx(-22.9)


def test_centroides_cliente_sin_coordenadas_se_ignora() -> None:
    # Arrange
    geo = pd.DataFrame({
        "geolocation_zip_code_prefix": [1000],
        "geolocation_lat": [-23.5], "geolocation_lng": [-46.6],
    })
    clientes = pd.DataFrame({
        "customer_zip_code_prefix": [1000, 99999],
        "customer_state": ["SP", "AM"],
    })
    # Act
    ubicaciones = etl.centroides_por_estado(geo, clientes)
    # Assert
    assert [u.estado for u in ubicaciones] == ["SP"]


# ---------- limpieza ----------

def test_limpiar_pedidos(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Act
    pedidos, rechazos = etl.limpiar_pedidos(tablas_mini["pedidos"], tablas_mini["clientes"])
    # Assert
    fila = pedidos.set_index("order_id")
    assert oid(5) not in fila.index  # entrega antes de la compra
    assert rechazos == {"Pedido.fecha_entrega": 1}
    assert fila.loc[oid(1), "dias_retraso"] == -5
    assert fila.loc[oid(2), "dias_retraso"] == 10
    assert fila.loc[oid(2), "dias_entrega"] == 18
    # sin entrega: no se imputa, se marca
    assert not fila.loc[oid(3), "entregado"]
    assert pd.isna(fila.loc[oid(3), "dias_retraso"])
    assert not fila.loc[oid(3), "incoherente"]  # cancelado: coherente
    assert fila.loc[oid(4), "incoherente"]       # delivered sin fecha
    assert pedidos["estado_pedido"].dtype == "category"


def test_limpiar_resenas_duplicados_y_comentarios(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Act
    resenas, rechazos, duplicados = etl.limpiar_resenas(tablas_mini["resenas"])
    # Assert
    assert not rechazos
    # review_id 101 repetido (se queda la primera) y pedido 1 con 2 reseñas
    # (se queda la mas reciente, 101)
    assert duplicados == 2
    assert list(resenas["review_id"]) == [oid(101), oid(102), oid(103), oid(104), oid(107)]
    assert resenas.set_index("review_id").loc[oid(101), "order_id"] == oid(1)
    assert resenas["review_score"].dtype == "int8"
    assert list(resenas["tiene_comentario"]) == [True, True, False, True, True]


@pytest.mark.parametrize("comentario", [None, "", "   ", "\n"])
def test_limpiar_resenas_comentario_vacio(
    tablas_mini: dict[str, pd.DataFrame], comentario: str | None
) -> None:
    # Arrange
    resenas = tablas_mini["resenas"].iloc[:1].copy()
    resenas["review_comment_message"] = [comentario]
    # Act
    limpias, _, _ = etl.limpiar_resenas(resenas)
    # Assert
    assert not limpias["tiene_comentario"].iloc[0]
    assert pd.isna(limpias["comentario"].iloc[0])


def test_validar_filas_detecta_campos(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Arrange
    resenas = tablas_mini["resenas"].rename(columns=etl.RENOMBRAR_RESENAS).iloc[:2].copy()
    resenas.loc[resenas.index[1], "review_score"] = 9
    # Act
    resultado = list(etl.validar_filas(resenas, etl.Resena))
    # Assert
    assert resultado == [(0, []), (1, ["review_score"])]


def test_agregar_items(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Act
    items = etl.agregar_items(tablas_mini["items"]).set_index("order_id")
    # Assert
    assert items.loc[oid(1), "precio_total"] == 30.0
    assert items.loc[oid(1), "flete"] == 10.0
    assert items.loc[oid(1), "n_items"] == 2


def test_limpieza_sin_avisos_de_pandas(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Arrange / Act / Assert: cualquier aviso (copias encadenadas, etc.) falla
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        etl.limpiar_pedidos(tablas_mini["pedidos"], tablas_mini["clientes"])
        etl.limpiar_resenas(tablas_mini["resenas"])


# ---------- interpolacion y media movil ----------

NAN = float("nan")


@pytest.mark.parametrize(
    "valores, max_hueco, esperado",
    [
        ([1.0, NAN, 3.0], 7, [1.0, 2.0, 3.0]),
        ([1.0, NAN, NAN, NAN, 5.0], 3, [1.0, 2.0, 3.0, 4.0, 5.0]),
        ([1.0, NAN, NAN, NAN, 5.0], 2, [1.0, NAN, NAN, NAN, 5.0]),  # hueco largo: entero NaN
        ([NAN, 2.0, NAN], 7, [NAN, 2.0, NAN]),                    # extremos: no extrapola
        ([], 7, []),
        ([1.0, 2.0], 7, [1.0, 2.0]),
    ],
)
def test_interpolar_huecos_cortos(
    valores: list[float], max_hueco: int, esperado: list[float]
) -> None:
    # Act
    resultado = etl.interpolar_huecos_cortos(pd.Series(valores, dtype=float), max_hueco)
    # Assert
    np.testing.assert_allclose(resultado.to_numpy(), esperado)


def test_interpolar_hueco_largo_no_rellena_a_medias() -> None:
    # Arrange: 10 nulos seguidos con limite 7 (interpolate(limit=7) rellenaria 7)
    serie = pd.Series([1.0] + [NAN] * 10 + [12.0])
    # Act
    resultado = etl.interpolar_huecos_cortos(serie, 7)
    # Assert
    assert resultado.isna().sum() == 10


@pytest.mark.parametrize("ventana", [1, 3, 7])
def test_media_movil_igual_que_rolling(ventana: int) -> None:
    # Arrange
    rng = np.random.default_rng(0)
    valores = rng.normal(size=30)
    valores[12] = np.nan
    # Act
    resultado = list(etl.media_movil(valores, ventana))
    # Assert
    esperado = pd.Series(valores).rolling(ventana).mean().to_numpy()
    np.testing.assert_allclose(resultado, esperado)


@pytest.mark.parametrize("ventana", [0, -1])
def test_media_movil_ventana_invalida(ventana: int) -> None:
    with pytest.raises(ValueError):
        list(etl.media_movil([1.0, 2.0], ventana))


def test_media_movil_vacia() -> None:
    assert list(etl.media_movil([], 3)) == []


def test_serie_puntuacion_diaria() -> None:
    # Arrange: SP con reseñas el dia 1 (5) y el dia 5 (1); RJ solo el dia 1
    datos = pd.DataFrame({
        "estado": ["SP", "SP", "SP", "RJ"],
        "fecha_creacion": pd.to_datetime(["2017-01-01 10:00", "2017-01-01 18:00",
                                          "2017-01-05 00:00", "2017-01-01 00:00"]),
        "review_score": [5, 5, 1, 4],
    })
    # Act
    serie = etl.serie_puntuacion_diaria(datos)
    # Assert
    sp = serie.loc[serie["estado"] == "SP"]
    np.testing.assert_allclose(sp["puntuacion_media"], [5.0, 4.0, 3.0, 2.0, 1.0])
    assert list(sp["interpolado"]) == [False, True, True, True, False]
    assert len(serie.loc[serie["estado"] == "RJ"]) == 1


# ---------- meteo ----------

def test_preparar_meteo_lluvia_sin_dia_de_entrega(meteo_mini: pd.DataFrame) -> None:
    # Act
    meteo = etl.preparar_meteo(meteo_mini)
    # Assert: dia 8 (precip 8) -> lluvia_7d = 1+...+7 = 28, sin incluir el 8
    sp = meteo.loc[meteo["estado"] == "SP"].reset_index(drop=True)
    assert sp.loc[:6, "lluvia_7d"].isna().all()
    assert sp.loc[7, "lluvia_7d"] == 28.0


def test_preparar_meteo_interpola_nulos(meteo_mini: pd.DataFrame) -> None:
    # Arrange: proteccion aunque la API real no traiga nulos
    meteo = meteo_mini.copy()
    meteo.loc[[3, 4], "temp_max"] = np.nan        # hueco corto: se rellena
    meteo.loc[10:14, "precipitacion"] = np.nan    # hueco de 5 > 3: no
    # Act
    preparada = etl.preparar_meteo(meteo)
    # Assert
    sp = preparada.loc[preparada["estado"] == "SP"].reset_index(drop=True)
    assert sp.loc[[3, 4], "temp_max"].notna().all()
    assert sp.loc[11:21, "lluvia_7d"].isna().all()


# ---------- union ----------

def test_unir_tablas_detecta_duplicados(tablas_mini: dict[str, pd.DataFrame]) -> None:
    # Arrange
    pedidos, _ = etl.limpiar_pedidos(tablas_mini["pedidos"], tablas_mini["clientes"])
    resenas, _, _ = etl.limpiar_resenas(tablas_mini["resenas"])
    duplicados = pd.concat([pedidos, pedidos.iloc[:1]])
    items = etl.agregar_items(tablas_mini["items"])
    # Act / Assert
    with pytest.raises(pd.errors.MergeError):
        etl.unir_tablas(resenas, duplicados, items)


def test_anadir_meteo_normaliza_fecha(
    tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame
) -> None:
    # Arrange
    pedidos, _ = etl.limpiar_pedidos(tablas_mini["pedidos"], tablas_mini["clientes"])
    resenas, _, _ = etl.limpiar_resenas(tablas_mini["resenas"])
    datos = etl.unir_tablas(resenas, pedidos, etl.agregar_items(tablas_mini["items"]))
    # Act
    con_meteo = etl.anadir_meteo(datos, etl.preparar_meteo(meteo_mini)).set_index("order_id")
    # Assert: pedido 1 entregado 2017-01-05 15:00 en SP (dia 17 de la serie)
    assert con_meteo.loc[oid(1), "lluvia_7d"] == sum(range(10, 17))
    assert con_meteo.loc[oid(2), "temp_max_entrega"] == 32.0  # RJ
    assert pd.isna(con_meteo.loc[oid(3), "lluvia_7d"])       # no entregado
    assert con_meteo["estado"].dtype == "category"


@pytest.mark.parametrize(
    "dias, clase",
    [(-5, "a tiempo"), (0, "a tiempo"), (1, "1-3 dias"), (7, "4-7 dias"),
     (14, "8-14 dias"), (30, ">14 dias")],
)
def test_clasificar_retraso_limites(dias: int, clase: str) -> None:
    assert etl.clasificar_retraso(pd.Series([dias])).iloc[0] == clase


# ---------- modelo y muestra ----------

def test_resenas_modelo_filtra_y_etiqueta() -> None:
    # Arrange
    datos = pd.DataFrame({
        "review_id": ["a", "b", "c", "d"],
        "comentario": ["bom", None, "ok", "ruim"],
        "tiene_comentario": [True, False, True, True],
        "review_score": [5, 1, 3, 2],
        "estado": ["SP"] * 4,
    })
    # Act
    modelo = etl.resenas_modelo(datos)
    # Assert
    assert list(modelo["review_id"]) == ["a", "d"]
    assert list(modelo["etiqueta"]) == [1, 0]
    assert "texto" in modelo.columns


def test_muestra_estratificada() -> None:
    # Arrange
    modelo = pd.DataFrame({"texto": ["t"] * 1000, "etiqueta": [1] * 800 + [0] * 200})
    # Act
    muestra_1 = etl.muestra_estratificada(modelo, tamano=100, semilla=1)
    muestra_2 = etl.muestra_estratificada(modelo, tamano=100, semilla=1)
    pequena = etl.muestra_estratificada(modelo.iloc[:10], tamano=100)
    # Assert
    assert len(muestra_1) == 100
    assert muestra_1["etiqueta"].sum() == 80   # mantiene la proporcion 80/20
    pd.testing.assert_frame_equal(muestra_1, muestra_2)  # determinista
    assert len(pequena) == 10


# ---------- ETL completo ----------

def test_ejecutar_etl(tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame) -> None:
    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resultado = etl.ejecutar_etl(tablas_mini, meteo_mini)
    # Assert
    m = resultado.metricas
    assert m["filas_datos"] == 4                 # pedido 5 rechazado
    assert m["no_entregados"] == 2
    assert m["incoherentes_delivered_sin_fecha"] == 1
    assert m["sin_comentario"] == 1              # cuenta en estadisticas...
    assert m["filas_modelo"] == 2                # ...pero no en el modelo
    assert m["neutras_excluidas_modelo"] == 1
    assert m["entregas_fuera_rango_meteo"] == 0
    assert resultado.rechazos == {"Pedido.fecha_entrega": 1}
    assert set(resultado.tablas) >= {"puntuacion_por_retraso", "pca_pesos"}
    assert resultado.tablas["pca_pesos"].shape == (len(analisis.COLUMNAS_PCA), 2)


def test_cargar_tablas_ids_como_texto(
    tmp_path: Path, tablas_mini: dict[str, pd.DataFrame]
) -> None:
    # Arrange: ids solo con digitos ("000...01")
    for nombre, fichero in etl.FICHEROS_OLIST.items():
        tablas_mini[nombre].to_csv(tmp_path / fichero, index=False)
    # Act
    tablas = etl.cargar_tablas(tmp_path)
    # Assert
    assert tablas["pedidos"]["order_id"].iloc[0] == oid(1)
    assert tablas["resenas"]["review_id"].iloc[0] == oid(101)


@pytest.mark.parametrize(
    "fechas",
    [["2017-01-05 15:00:00", "2017-01-05"], ["2017-01-05T15:00", "basura"]],
)
def test_limpiar_pedidos_fechas_formatos_mezclados(
    tablas_mini: dict[str, pd.DataFrame], fechas: list[str]
) -> None:
    # Arrange
    pedidos = tablas_mini["pedidos"].iloc[:2].copy()
    pedidos["order_delivered_customer_date"] = fechas
    # Act
    limpios, _ = etl.limpiar_pedidos(pedidos, tablas_mini["clientes"])
    # Assert: el primero nunca se pierde; "basura" pasa a NaT (no entregado)
    assert limpios["fecha_entrega"].iloc[0] == pd.Timestamp("2017-01-05 15:00")
    assert limpios["entregado"].iloc[1] == (fechas[1] != "basura")


def test_generar_informe(tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame) -> None:
    # Arrange
    resultado = etl.ejecutar_etl(tablas_mini, meteo_mini)
    # Act
    informe = etl.generar_informe(resultado)
    sin_rechazos = etl.generar_informe(
        etl.ResultadoEtl(resultado.datos, resultado.modelo, resultado.serie, {}, {})
    )
    # Assert
    assert "Pedido.fecha_entrega" in informe
    assert "PUNTUACION_POR_RETRASO" in informe
    assert "ninguno" in sin_rechazos


def test_main_escribe_parquets(
    tmp_path: Path, tablas_mini: dict[str, pd.DataFrame], meteo_mini: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Arrange
    raw = tmp_path / "raw"
    raw.mkdir()
    for nombre, fichero in etl.FICHEROS_OLIST.items():
        tablas_mini[nombre].to_csv(raw / fichero, index=False)
    ruta_meteo = tmp_path / "meteo.parquet"
    meteo_mini.to_parquet(ruta_meteo, index=False)
    salida = tmp_path / "processed"
    muestra = tmp_path / "sample_data.parquet"
    # Act
    etl.main(["--raw", str(raw), "--meteo", str(ruta_meteo),
              "--salida", str(salida), "--muestra", str(muestra)])
    # Assert
    assert "METRICAS" in capsys.readouterr().out
    modelo = pd.read_parquet(salida / "resenas_modelo.parquet")
    assert list(modelo["etiqueta"]) == [1, 0]
    assert len(pd.read_parquet(salida / "pedidos_enriquecidos.parquet")) == 4
    assert (salida / "serie_puntuacion_estado.parquet").exists()
    assert len(pd.read_parquet(muestra)) == 2
