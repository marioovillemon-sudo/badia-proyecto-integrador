"""Contratos de datos del proyecto con Pydantic v2.

Validan las filas de Olist (reseñas y pedidos) y los datos de Open-Meteo
antes de procesarlos. Los nulos se aceptan como None: se imputan en el ETL.
"""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationInfo, field_validator

LONGITUD_ID: int = 32
PUNTUACION_MIN: int = 1
PUNTUACION_MAX: int = 5
LONGITUD_ESTADO: int = 2
# limites aproximados de Brasil continental
LAT_MIN: float = -34.0
LAT_MAX: float = 6.0
LON_MIN: float = -74.0
LON_MAX: float = -34.0
ESTADOS_BRASIL: frozenset[str] = frozenset({
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS",
    "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC",
    "SP", "SE", "TO",
})
CARACTERES_HEX: frozenset[str] = frozenset("0123456789abcdef")


def comprobar_hex(valor: str) -> str:
    """Comprueba que un id solo tiene caracteres hexadecimales.

    Args:
        valor: Id de Olist (32 caracteres).

    Returns:
        El id en minusculas.

    Raises:
        ValueError: Si contiene caracteres no hexadecimales.
    """
    if not set(valor.lower()) <= CARACTERES_HEX:
        raise ValueError(f"id no hexadecimal: {valor!r}")
    return valor.lower()


def normalizar_estado(valor: Any) -> Any:
    """Quita espacios y pasa a mayusculas la sigla del estado.

    Se usa en modo "before" para que min_length/max_length vean la sigla
    ya limpia. Si no es texto se devuelve tal cual y Pydantic dara el error.

    Args:
        valor: Valor recibido (cualquier tipo).

    Returns:
        La sigla limpia, o el valor original si no es texto.
    """
    if isinstance(valor, str):
        return valor.strip().upper()
    return valor


def comprobar_estado(valor: str) -> str:
    """Comprueba que la sigla es uno de los 27 estados de Brasil.

    Args:
        valor: Sigla ya normalizada.

    Returns:
        La misma sigla.

    Raises:
        ValueError: Si la sigla no existe.
    """
    if valor not in ESTADOS_BRASIL:
        raise ValueError(f"estado desconocido: {valor!r}")
    return valor


class Resena(BaseModel):
    """Reseña de un pedido (tabla olist_order_reviews)."""

    review_id: str = Field(min_length=LONGITUD_ID, max_length=LONGITUD_ID)
    order_id: str = Field(min_length=LONGITUD_ID, max_length=LONGITUD_ID)
    review_score: int = Field(ge=PUNTUACION_MIN, le=PUNTUACION_MAX)
    comentario: str | None = None
    fecha_creacion: datetime

    @field_validator("review_id", "order_id")
    @classmethod
    def validar_ids(cls, valor: str) -> str:
        """Los ids de Olist son hexadecimales.

        Args:
            valor: Valor del campo.

        Returns:
            Id en minusculas.

        Raises:
            ValueError: Si no es hexadecimal.
        """
        return comprobar_hex(valor)

    @field_validator("comentario")
    @classmethod
    def limpiar_comentario(cls, valor: str | None) -> str | None:
        """Un comentario vacio o solo con espacios pasa a None.

        Args:
            valor: Valor del campo.

        Returns:
            Comentario sin espacios extremos, o None.
        """
        if valor is None or not valor.strip():
            return None
        return valor.strip()


class Pedido(BaseModel):
    """Pedido con el estado del cliente (olist_orders + olist_customers)."""

    order_id: str = Field(min_length=LONGITUD_ID, max_length=LONGITUD_ID)
    estado: str = Field(min_length=LONGITUD_ESTADO, max_length=LONGITUD_ESTADO)
    fecha_compra: datetime
    fecha_entrega: datetime | None = None
    fecha_estimada: datetime

    @field_validator("order_id")
    @classmethod
    def validar_id(cls, valor: str) -> str:
        """El id de Olist es hexadecimal.

        Args:
            valor: Valor del campo.

        Returns:
            Id en minusculas.

        Raises:
            ValueError: Si no es hexadecimal.
        """
        return comprobar_hex(valor)

    @field_validator("estado", mode="before")
    @classmethod
    def limpiar_estado(cls, valor: Any) -> Any:
        """Normaliza la sigla antes de comprobar su longitud.

        Args:
            valor: Valor del campo.

        Returns:
            Sigla limpia (ver normalizar_estado).
        """
        return normalizar_estado(valor)

    @field_validator("estado")
    @classmethod
    def validar_estado(cls, valor: str) -> str:
        """La sigla debe ser un estado de Brasil.

        Args:
            valor: Valor del campo.

        Returns:
            La misma sigla.

        Raises:
            ValueError: Si no es un estado.
        """
        return comprobar_estado(valor)

    @field_validator("fecha_entrega")
    @classmethod
    def entrega_tras_compra(
        cls, valor: datetime | None, info: ValidationInfo
    ) -> datetime | None:
        """La entrega no puede ser anterior a la compra.

        Args:
            valor: Valor del campo.
            info: Campos ya validados (fecha_compra).

        Returns:
            La fecha sin cambios.

        Raises:
            ValueError: Si es anterior a fecha_compra.
        """
        compra = info.data.get("fecha_compra")
        if valor is not None and compra is not None and valor < compra:
            raise ValueError("fecha_entrega anterior a fecha_compra")
        return valor


class Ubicacion(BaseModel):
    """Punto representativo de un estado (centroide de sus clientes)."""

    estado: str = Field(min_length=LONGITUD_ESTADO, max_length=LONGITUD_ESTADO)
    latitud: float = Field(ge=LAT_MIN, le=LAT_MAX)
    longitud: float = Field(ge=LON_MIN, le=LON_MAX)

    @field_validator("estado", mode="before")
    @classmethod
    def limpiar_estado(cls, valor: Any) -> Any:
        """Normaliza la sigla antes de comprobar su longitud.

        Args:
            valor: Valor del campo.

        Returns:
            Sigla limpia (ver normalizar_estado).
        """
        return normalizar_estado(valor)

    @field_validator("estado")
    @classmethod
    def validar_estado(cls, valor: str) -> str:
        """La sigla debe ser un estado de Brasil.

        Args:
            valor: Valor del campo.

        Returns:
            La misma sigla.

        Raises:
            ValueError: Si no es un estado.
        """
        return comprobar_estado(valor)


class PeticionMeteo(BaseModel):
    """Peticion de meteo diaria para una ubicacion y un rango de fechas."""

    ubicacion: Ubicacion
    fecha_inicio: date
    fecha_fin: date

    @field_validator("fecha_fin")
    @classmethod
    def fin_tras_inicio(cls, valor: date, info: ValidationInfo) -> date:
        """El rango no puede estar invertido.

        Args:
            valor: Valor del campo.
            info: Campos ya validados (fecha_inicio).

        Returns:
            La fecha sin cambios.

        Raises:
            ValueError: Si es anterior a fecha_inicio.
        """
        inicio = info.data.get("fecha_inicio")
        if inicio is not None and valor < inicio:
            raise ValueError("fecha_fin anterior a fecha_inicio")
        return valor


class DiaMeteo(BaseModel):
    """Meteo de un dia. Open-Meteo puede devolver null: se acepta como None."""

    fecha: date
    temp_min: float | None = None
    temp_max: float | None = None
    precipitacion: float | None = Field(default=None, ge=0)

    @field_validator("temp_max")
    @classmethod
    def max_mayor_que_min(cls, valor: float | None, info: ValidationInfo) -> float | None:
        """La maxima no puede ser menor que la minima (si hay ambas).

        Args:
            valor: Valor del campo.
            info: Campos ya validados (temp_min).

        Returns:
            La temperatura sin cambios.

        Raises:
            ValueError: Si temp_max < temp_min.
        """
        minima = info.data.get("temp_min")
        if valor is not None and minima is not None and valor < minima:
            raise ValueError("temp_max menor que temp_min")
        return valor
