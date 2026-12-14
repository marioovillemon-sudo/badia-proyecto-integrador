"""Tests de los contratos Pydantic."""

from datetime import date, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from src.ingesta.esquemas import DiaMeteo, Pedido, PeticionMeteo, Resena, Ubicacion

ID_OK = "a" * 32
FECHA = datetime(2017, 5, 1, 10, 0)


def crear_resena(**cambios: Any) -> Resena:
    """Crea una reseña valida aplicando los cambios indicados."""
    datos: dict[str, Any] = {
        "review_id": ID_OK, "order_id": "0123456789ABCDEF" * 2,
        "review_score": 5, "comentario": "bom", "fecha_creacion": FECHA,
    }
    datos.update(cambios)
    return Resena(**datos)


@pytest.mark.parametrize("puntuacion", [1, 5])
def test_resena_puntuacion_limites_validos(puntuacion: int) -> None:
    # Act
    resena = crear_resena(review_score=puntuacion)
    # Assert
    assert resena.review_score == puntuacion


@pytest.mark.parametrize("puntuacion", [0, 6, None, -1])
def test_resena_puntuacion_invalida(puntuacion: Any) -> None:
    with pytest.raises(ValidationError):
        crear_resena(review_score=puntuacion)


@pytest.mark.parametrize("review_id", ["", "a" * 31, "a" * 33, "z" * 32])
def test_resena_id_invalido(review_id: str) -> None:
    with pytest.raises(ValidationError):
        crear_resena(review_id=review_id)


def test_resena_ids_en_minusculas() -> None:
    # Act
    resena = crear_resena()
    # Assert
    assert resena.order_id == "0123456789abcdef" * 2


@pytest.mark.parametrize(
    "comentario, esperado",
    [(None, None), ("", None), ("   ", None), ("  bom  ", "bom")],
)
def test_resena_limpia_comentario(comentario: str | None, esperado: str | None) -> None:
    # Act
    resena = crear_resena(comentario=comentario)
    # Assert
    assert resena.comentario == esperado


@pytest.mark.parametrize("estado, esperado", [("sp", "SP"), (" rj ", "RJ"), ("DF", "DF")])
def test_ubicacion_normaliza_estado(estado: str, esperado: str) -> None:
    # Act
    ubicacion = Ubicacion(estado=estado, latitud=-23.5, longitud=-46.6)
    # Assert
    assert ubicacion.estado == esperado


@pytest.mark.parametrize("estado", ["XX", "", "SPP", None, 12])
def test_ubicacion_estado_invalido(estado: Any) -> None:
    with pytest.raises(ValidationError):
        Ubicacion(estado=estado, latitud=-23.5, longitud=-46.6)


@pytest.mark.parametrize("latitud, longitud", [(-34.0, -74.0), (6.0, -34.0)])
def test_ubicacion_bordes_de_brasil(latitud: float, longitud: float) -> None:
    # Act
    ubicacion = Ubicacion(estado="SP", latitud=latitud, longitud=longitud)
    # Assert
    assert ubicacion.latitud == latitud


@pytest.mark.parametrize("latitud, longitud", [(48.8, 2.3), (-34.1, -46.0), (-23.5, -33.9)])
def test_ubicacion_fuera_de_brasil(latitud: float, longitud: float) -> None:
    with pytest.raises(ValidationError):
        Ubicacion(estado="SP", latitud=latitud, longitud=longitud)


def test_pedido_valido_sin_entrega() -> None:
    # Act
    pedido = Pedido(
        order_id=ID_OK, estado="sp", fecha_compra=FECHA, fecha_estimada=FECHA
    )
    # Assert
    assert pedido.fecha_entrega is None
    assert pedido.estado == "SP"


def test_pedido_entrega_anterior_a_compra() -> None:
    with pytest.raises(ValidationError, match="anterior a fecha_compra"):
        Pedido(
            order_id=ID_OK, estado="SP", fecha_compra=FECHA,
            fecha_entrega=datetime(2017, 4, 1), fecha_estimada=FECHA,
        )


def test_peticion_rango_invertido() -> None:
    # Arrange
    ubicacion = Ubicacion(estado="SP", latitud=-23.5, longitud=-46.6)
    # Act / Assert
    with pytest.raises(ValidationError, match="anterior a fecha_inicio"):
        PeticionMeteo(ubicacion=ubicacion, fecha_inicio=date(2017, 2, 1), fecha_fin=date(2017, 1, 1))


@pytest.mark.parametrize(
    "datos",
    [
        {"temp_min": 20.0, "temp_max": 30.0, "precipitacion": 0.0},
        {"temp_min": None, "temp_max": None, "precipitacion": None},
        {"temp_min": 25.0, "temp_max": 25.0},
    ],
)
def test_dia_meteo_valido(datos: dict[str, Any]) -> None:
    # Act
    dia = DiaMeteo(fecha=date(2017, 1, 1), **datos)
    # Assert
    assert dia.fecha == date(2017, 1, 1)


@pytest.mark.parametrize(
    "datos",
    [{"temp_min": 30.0, "temp_max": 20.0}, {"precipitacion": -1.0}],
)
def test_dia_meteo_invalido(datos: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DiaMeteo(fecha=date(2017, 1, 1), **datos)
