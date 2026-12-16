"""Fixtures compartidas por los tests."""

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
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


# ---------- mini-tablas de Olist (ETL y analisis) ----------

def oid(numero: int) -> str:
    """Id hexadecimal de 32 caracteres como los de Olist."""
    return f"{numero:032x}"


@pytest.fixture
def tablas_mini() -> dict[str, pd.DataFrame]:
    """5 pedidos: 2 entregados (uno tarde), 1 cancelado, 1 delivered sin
    fecha (incoherente) y 1 con entrega antes de la compra (lo rechaza Pydantic).
    """
    pedidos = pd.DataFrame({
        "order_id": [oid(i) for i in range(1, 6)],
        "customer_id": [f"c{i}" for i in range(1, 6)],
        "order_status": ["delivered", "delivered", "canceled", "delivered", "delivered"],
        "order_purchase_timestamp": ["2017-01-01 10:00", "2017-01-02 11:00",
                                     "2017-01-03 09:00", "2017-01-04 08:00", "2017-01-10 08:00"],
        "order_approved_at": [None] * 5,
        "order_delivered_carrier_date": [None] * 5,
        "order_delivered_customer_date": ["2017-01-05 15:00", "2017-01-20 18:30",
                                          None, None, "2017-01-05 08:00"],
        "order_estimated_delivery_date": ["2017-01-10 00:00", "2017-01-10 00:00",
                                          "2017-01-12 00:00", "2017-01-12 00:00",
                                          "2017-01-20 00:00"],
    })
    clientes = pd.DataFrame({
        "customer_id": [f"c{i}" for i in range(1, 6)],
        "customer_unique_id": [f"u{i}" for i in range(1, 6)],
        "customer_zip_code_prefix": [1000, 20000, 1000, 1000, 1000],
        "customer_city": ["sao paulo", "rio", "sao paulo", "sao paulo", "sao paulo"],
        "customer_state": ["SP", "RJ", "SP", "SP", "SP"],
    })
    resenas = pd.DataFrame({
        "review_id": [oid(101), oid(102), oid(103), oid(104), oid(101), oid(106), oid(107)],
        "order_id": [oid(1), oid(2), oid(3), oid(4), oid(2), oid(1), oid(5)],
        "review_score": [5, 1, 2, 3, 4, 4, 5],
        "review_comment_title": [None] * 7,
        "review_comment_message": ["Muito bom", "Atrasou demais", None, "ok", "dup",
                                   "antigua", "x"],
        "review_creation_date": ["2017-01-06", "2017-01-21", "2017-01-13", "2017-01-13",
                                 "2017-01-21", "2017-01-06", "2017-01-06"],
        "review_answer_timestamp": ["2017-01-07 10:00", "2017-01-22 10:00", "2017-01-14 10:00",
                                    "2017-01-14 10:00", "2017-01-22 11:00", "2017-01-06 12:00",
                                    "2017-01-07 10:00"],
    })
    items = pd.DataFrame({
        "order_id": [oid(1), oid(1), oid(2)],
        "order_item_id": [1, 2, 1],
        "product_id": ["p1", "p2", "p3"],
        "seller_id": ["s1", "s1", "s2"],
        "shipping_limit_date": ["2017-01-02"] * 3,
        "price": [10.0, 20.0, 50.0],
        "freight_value": [5.0, 5.0, 12.5],
    })
    return {"pedidos": pedidos, "resenas": resenas, "clientes": clientes, "items": items}


@pytest.fixture
def meteo_mini() -> pd.DataFrame:
    """Meteo diaria de SP y RJ; precipitacion = numero de dia (1, 2, 3...)."""
    fechas = pd.date_range("2016-12-20", "2017-01-31", freq="D")
    trozos = [
        pd.DataFrame({
            "estado": estado, "fecha": fechas,
            "temp_min": 20.0, "temp_max": 30.0 + desfase,
            "precipitacion": np.arange(1, len(fechas) + 1, dtype=float),
        })
        for estado, desfase in [("SP", 0.0), ("RJ", 2.0)]
    ]
    return pd.concat(trozos, ignore_index=True)
