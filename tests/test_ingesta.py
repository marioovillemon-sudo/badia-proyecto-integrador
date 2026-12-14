"""Tests del cliente asincrono de Open-Meteo (sin red: todo simulado)."""

import asyncio
import copy
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from src.ingesta import cliente_api
from src.ingesta.cliente_api import (
    ErrorApi,
    ErrorReintentable,
    construir_parametros,
    descargar_meteo,
    parsear_respuesta,
    pedir_meteo,
)
from src.ingesta.esquemas import ESTADOS_BRASIL, DiaMeteo, PeticionMeteo, Ubicacion

TIMEOUT = "timeout"  # marca para simular un timeout en las secuencias


def crear_respuesta(codigo: int, json: dict[str, Any] | None = None) -> httpx.Response:
    """Respuesta httpx real con el codigo y el JSON indicados."""
    peticion = httpx.Request("GET", cliente_api.URL_ARCHIVO)
    return httpx.Response(codigo, json=json if json is not None else {}, request=peticion)


def crear_cliente(efectos: list[Any]) -> MagicMock:
    """Cliente HTTP falso: cada llamada a get devuelve (o lanza) el siguiente efecto."""
    cliente = MagicMock(spec=httpx.AsyncClient)
    cliente.get = AsyncMock(side_effect=efectos)
    return cliente


def crear_peticiones(numero: int) -> list[PeticionMeteo]:
    """Crea `numero` peticiones validas, una por estado distinto."""
    estados = sorted(ESTADOS_BRASIL)[:numero]
    return [
        PeticionMeteo(
            ubicacion=Ubicacion(estado=e, latitud=-10.0, longitud=-50.0),
            fecha_inicio=date(2017, 1, 1), fecha_fin=date(2017, 1, 2),
        )
        for e in estados
    ]


# ---------- parsear_respuesta (logica pura, sin HTTP) ----------

def test_parsear_respuesta_normal(respuesta_open_meteo: dict[str, Any]) -> None:
    # Act
    dias = list(parsear_respuesta(respuesta_open_meteo))
    # Assert
    assert len(dias) == 3
    assert dias[0] == DiaMeteo(fecha=date(2017, 1, 1), temp_max=30.1, temp_min=20.2, precipitacion=0.0)
    assert dias[1].temp_max is None  # los nulos se mantienen: se imputan en el ETL
    assert dias[2].temp_min is None


@pytest.mark.parametrize(
    "datos",
    [{}, {"daily": {}}, {"daily": {"time": [], "temperature_2m_max": [],
                                   "temperature_2m_min": [], "precipitation_sum": []}}],
)
def test_parsear_respuesta_vacia(datos: dict[str, Any]) -> None:
    assert list(parsear_respuesta(datos)) == []


def test_parsear_respuesta_longitudes_distintas(respuesta_open_meteo: dict[str, Any]) -> None:
    # Arrange
    datos = copy.deepcopy(respuesta_open_meteo)
    datos["daily"]["precipitation_sum"].pop()
    # Act / Assert
    with pytest.raises(ValueError, match="distinta longitud"):
        list(parsear_respuesta(datos))


def test_parsear_respuesta_dato_invalido(respuesta_open_meteo: dict[str, Any]) -> None:
    # Arrange
    datos = copy.deepcopy(respuesta_open_meteo)
    datos["daily"]["precipitation_sum"][0] = -5.0
    # Act / Assert
    with pytest.raises(ValidationError):
        list(parsear_respuesta(datos))


def test_construir_parametros(peticion_sp: PeticionMeteo) -> None:
    # Act
    params = construir_parametros(peticion_sp)
    # Assert
    assert params["timezone"] == "America/Sao_Paulo"
    assert params["daily"] == "temperature_2m_max,temperature_2m_min,precipitation_sum"
    assert params["start_date"] == "2017-01-01"


# ---------- pedir_meteo (HTTP simulado con MagicMock) ----------

async def test_pedir_meteo_envia_parametros(
    peticion_sp: PeticionMeteo, respuesta_open_meteo: dict[str, Any]
) -> None:
    # Arrange
    cliente = crear_cliente([crear_respuesta(200, respuesta_open_meteo)])
    # Act
    dias = await pedir_meteo(cliente, peticion_sp)
    # Assert
    assert len(dias) == 3
    cliente.get.assert_awaited_once_with(
        cliente_api.URL_ARCHIVO,
        params={
            "latitude": -23.5,
            "longitude": -46.6,
            "start_date": "2017-01-01",
            "end_date": "2017-01-03",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "America/Sao_Paulo",
        },
    )


@pytest.mark.parametrize(
    "secuencia",
    [[200], [429, 200], [503, 502, 200], [TIMEOUT, 200], [429, TIMEOUT, 500, 504, 200]],
)
@pytest.mark.usefixtures("sin_espera")
async def test_pedir_meteo_reintenta_y_acaba_bien(
    secuencia: list[Any], peticion_sp: PeticionMeteo, respuesta_open_meteo: dict[str, Any]
) -> None:
    # Arrange
    efectos = [
        httpx.ReadTimeout("lento") if c == TIMEOUT else crear_respuesta(c, respuesta_open_meteo)
        for c in secuencia
    ]
    cliente = crear_cliente(efectos)
    # Act
    dias = await pedir_meteo(cliente, peticion_sp)
    # Assert
    assert len(dias) == 3
    assert cliente.get.await_count == len(secuencia)


@pytest.mark.parametrize("codigo", [429, 500, 503])
@pytest.mark.usefixtures("sin_espera")
async def test_pedir_meteo_agota_intentos(codigo: int, peticion_sp: PeticionMeteo) -> None:
    # Arrange
    cliente = crear_cliente([crear_respuesta(codigo)] * cliente_api.MAX_INTENTOS)
    # Act / Assert
    with pytest.raises(ErrorReintentable):
        await pedir_meteo(cliente, peticion_sp)
    assert cliente.get.await_count == cliente_api.MAX_INTENTOS


@pytest.mark.usefixtures("sin_espera")
async def test_pedir_meteo_timeout_siempre(peticion_sp: PeticionMeteo) -> None:
    # Arrange
    cliente = crear_cliente([httpx.ReadTimeout("lento")] * cliente_api.MAX_INTENTOS)
    # Act / Assert
    with pytest.raises(httpx.TimeoutException):
        await pedir_meteo(cliente, peticion_sp)
    assert cliente.get.await_count == cliente_api.MAX_INTENTOS


@pytest.mark.parametrize("codigo", [400, 404])
@pytest.mark.usefixtures("sin_espera")
async def test_pedir_meteo_error_cliente_no_reintenta(
    codigo: int, peticion_sp: PeticionMeteo
) -> None:
    # Arrange
    cliente = crear_cliente([crear_respuesta(codigo)])
    # Act / Assert
    with pytest.raises(ErrorApi):
        await pedir_meteo(cliente, peticion_sp)
    assert cliente.get.await_count == 1


# ---------- descargar_meteo (gather + semaforo, pedir_meteo con monkeypatch) ----------

async def test_descargar_meteo_separa_fallos(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    peticiones = crear_peticiones(3)  # AC, AL, AM
    dia = DiaMeteo(fecha=date(2017, 1, 1), temp_min=20.0, temp_max=30.0, precipitacion=1.0)

    async def pedir_falso(cliente: Any, peticion: PeticionMeteo) -> list[DiaMeteo]:
        if peticion.ubicacion.estado == "AL":
            raise ErrorReintentable("HTTP 503")
        return [dia]

    monkeypatch.setattr(cliente_api, "pedir_meteo", pedir_falso)
    # Act
    resultados, fallos = await descargar_meteo(peticiones)
    # Assert
    assert sorted(resultados) == ["AC", "AM"]
    assert resultados["AC"] == [dia]
    assert dict(fallos) == {"ErrorReintentable": ["AL"]}


async def test_descargar_meteo_respeta_semaforo(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    peticiones = crear_peticiones(12)
    activas = 0
    maximo = 0

    async def pedir_lento(cliente: Any, peticion: PeticionMeteo) -> list[DiaMeteo]:
        nonlocal activas, maximo
        activas += 1
        maximo = max(maximo, activas)
        await asyncio.sleep(0.01)
        activas -= 1
        return []

    monkeypatch.setattr(cliente_api, "pedir_meteo", pedir_lento)
    # Act
    resultados, fallos = await descargar_meteo(peticiones)
    # Assert
    assert len(resultados) == 12
    assert not fallos
    assert maximo == cliente_api.MAX_CONCURRENCIA


# ---------- tabla, Parquet y flujo completo (tmp_path) ----------

def test_resultados_a_dataframe_vacio() -> None:
    # Act
    tabla = cliente_api.resultados_a_dataframe({})
    # Assert
    assert tabla.empty
    assert list(tabla.columns) == cliente_api.COLUMNAS_METEO


def test_guardar_y_releer_parquet(tmp_path: Path, respuesta_open_meteo: dict[str, Any]) -> None:
    # Arrange
    dias = list(parsear_respuesta(respuesta_open_meteo))
    tabla = cliente_api.resultados_a_dataframe({"SP": dias, "RJ": dias})
    ruta = tmp_path / "sub" / "meteo.parquet"
    # Act
    cliente_api.guardar_meteo(tabla, ruta)
    releida = pd.read_parquet(ruta)
    # Assert
    assert len(releida) == 6
    assert releida["estado"].dtype == "category"
    assert pd.api.types.is_datetime64_any_dtype(releida["fecha"])
    assert releida["temp_max"].isna().sum() == 2


def test_rango_fechas() -> None:
    # Arrange
    pedidos = pd.DataFrame({
        cliente_api.COL_COMPRA: ["2017-03-01 10:00", "2016-09-04 21:15", "basura"],
        cliente_api.COL_ENTREGA: ["2017-03-10 09:00", None, "2018-10-17 13:22"],
    })
    # Act
    inicio, fin = cliente_api.rango_fechas(pedidos)
    # Assert
    assert inicio == date(2016, 9, 4)
    assert fin == date(2018, 10, 17)


def test_main_escribe_parquet(
    tmp_path: Path, csv_olist: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    recibidas: list[PeticionMeteo] = []

    async def descargar_falso(
        peticiones: list[PeticionMeteo],
    ) -> tuple[dict[str, list[DiaMeteo]], dict[str, list[str]]]:
        recibidas.extend(peticiones)
        dia = DiaMeteo(fecha=date(2017, 1, 1), temp_min=20.0, temp_max=30.0, precipitacion=0.0)
        return {"SP": [dia]}, {"ErrorApi": ["RJ"]}

    monkeypatch.setattr(cliente_api, "descargar_meteo", descargar_falso)
    salida = tmp_path / "meteo.parquet"
    # Act
    cliente_api.main([
        "--geo", str(csv_olist["geo"]), "--clientes", str(csv_olist["clientes"]),
        "--pedidos", str(csv_olist["pedidos"]), "--salida", str(salida),
    ])
    # Assert
    assert [p.ubicacion.estado for p in recibidas] == ["RJ", "SP"]
    assert recibidas[0].fecha_inicio == date(2016, 10, 1)
    assert recibidas[0].fecha_fin == date(2017, 1, 20)
    releida = pd.read_parquet(salida)
    assert list(releida["estado"]) == ["SP"]
