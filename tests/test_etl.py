"""Tests del ETL (de momento, centroides por estado)."""

from pathlib import Path

import pandas as pd
import pytest

from src.procesamiento.etl_pipeline import centroides_por_estado, filtrar_dentro_de_brasil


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
    filtrado = filtrar_dentro_de_brasil(geo)
    # Assert
    assert (len(filtrado) == 1) is dentro


def test_centroides_descarta_fuera_y_usa_mediana(csv_olist: dict[str, Path]) -> None:
    # Arrange
    geo = pd.read_csv(csv_olist["geo"])
    clientes = pd.read_csv(csv_olist["clientes"])
    # Act
    ubicaciones = centroides_por_estado(geo, clientes)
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
    ubicaciones = centroides_por_estado(geo, clientes)
    # Assert
    assert [u.estado for u in ubicaciones] == ["SP"]
