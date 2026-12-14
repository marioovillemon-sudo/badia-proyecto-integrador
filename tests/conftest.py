"""Fixtures compartidas por los tests."""

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from tenacity import wait_none

from src.ingesta import cliente_api
from src.ingesta.esquemas import PeticionMeteo, Ubicacion


@pytest.fixture(scope="session")
def respuesta_open_meteo() -> dict[str, Any]:
    """JSON con la misma estructura que Open-Meteo (3 dias, con nulos).

    No modificar en los tests (scope de sesion): usar copy.deepcopy.
    """
    return {
        "latitude": -23.5,
        "longitude": -46.6,
        "timezone": "America/Sao_Paulo",
        "daily": {
            "time": ["2017-01-01", "2017-01-02", "2017-01-03"],
            "temperature_2m_max": [30.1, None, 28.4],
            "temperature_2m_min": [20.2, 19.8, None],
            "precipitation_sum": [0.0, 12.5, 3.1],
        },
    }


@pytest.fixture
def peticion_sp() -> PeticionMeteo:
    """Peticion valida para Sao Paulo, enero de 2017."""
    return PeticionMeteo(
        ubicacion=Ubicacion(estado="SP", latitud=-23.5, longitud=-46.6),
        fecha_inicio=date(2017, 1, 1),
        fecha_fin=date(2017, 1, 3),
    )


@pytest.fixture
def sin_espera(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quita la espera de tenacity entre reintentos (tests rapidos)."""
    monkeypatch.setattr(cliente_api.pedir_meteo.retry, "wait", wait_none())  # type: ignore[attr-defined]


@pytest.fixture(scope="session")
def csv_olist(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Mini CSVs con las columnas reales de Olist, compartidos en la sesion.

    Incluye un punto fuera de Brasil (Paris) que debe descartarse.
    """
    carpeta = tmp_path_factory.mktemp("olist")
    geo = pd.DataFrame({
        "geolocation_zip_code_prefix": [1000, 1000, 1000, 20000],
        "geolocation_lat": [-23.5, -23.7, 48.8, -22.9],
        "geolocation_lng": [-46.6, -46.8, 2.3, -43.2],
        "geolocation_city": ["sao paulo", "sao paulo", "paris", "rio de janeiro"],
        "geolocation_state": ["SP", "SP", "SP", "RJ"],
    })
    clientes = pd.DataFrame({
        "customer_id": ["c1", "c2", "c3"],
        "customer_zip_code_prefix": [1000, 1000, 20000],
        "customer_state": ["SP", "SP", "RJ"],
    })
    pedidos = pd.DataFrame({
        "order_purchase_timestamp": ["2017-01-05 10:00:00", "2016-10-01 09:00:00"],
        "order_delivered_customer_date": ["2017-01-20 12:00:00", None],
    })
    rutas = {
        "geo": carpeta / "geo.csv",
        "clientes": carpeta / "clientes.csv",
        "pedidos": carpeta / "pedidos.csv",
    }
    geo.to_csv(rutas["geo"], index=False)
    clientes.to_csv(rutas["clientes"], index=False)
    pedidos.to_csv(rutas["pedidos"], index=False)
    return rutas
