"""Cliente asincrono de Open-Meteo (historico diario por estado).

Una peticion por estado con todo el rango de fechas, lanzadas a la vez con
asyncio.gather (maximo MAX_CONCURRENCIA simultaneas) y reintentos con
backoff exponencial (tenacity) ante 429, 5xx y timeouts.

Uso (desde la raiz del repo):
    python -m src.ingesta.cliente_api
"""

import argparse
import asyncio
import logging
from collections import defaultdict
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.ingesta.esquemas import DiaMeteo, PeticionMeteo, Ubicacion
from src.procesamiento.etl_pipeline import centroides_por_estado

URL_ARCHIVO: str = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES_DIARIAS: tuple[str, ...] = (
    "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
)
ZONA_HORARIA: str = "America/Sao_Paulo"  # Open-Meteo la exige con datos diarios
TIMEOUT_S: float = 10.0
MAX_INTENTOS: int = 5
ESPERA_MIN_S: int = 1
ESPERA_MAX_S: int = 30
MAX_CONCURRENCIA: int = 5
HTTP_OK: int = 200
MAX_CARACTERES_ERROR: int = 200  # recorte del cuerpo en los mensajes de error
CODIGOS_REINTENTABLES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
COLUMNAS_METEO: list[str] = ["estado", "fecha", "temp_min", "temp_max", "precipitacion"]

RUTA_GEO: Path = Path("data/raw/olist_geolocation_dataset.csv")
RUTA_CLIENTES: Path = Path("data/raw/olist_customers_dataset.csv")
RUTA_PEDIDOS: Path = Path("data/raw/olist_orders_dataset.csv")
RUTA_SALIDA: Path = Path("data/interim/meteo_estados.parquet")
COL_COMPRA: str = "order_purchase_timestamp"
COL_ENTREGA: str = "order_delivered_customer_date"

logger = logging.getLogger(__name__)


class ErrorReintentable(Exception):
    """Error temporal del servidor (429 o 5xx): merece reintentar."""


class ErrorApi(Exception):
    """Error del cliente (4xx salvo 429): reintentar no lo arregla."""


def construir_parametros(peticion: PeticionMeteo) -> dict[str, str | float]:
    """Crea los parametros de la URL para Open-Meteo.

    Args:
        peticion: Ubicacion y rango de fechas validados.

    Returns:
        Diccionario de parametros de la query.
    """
    return {
        "latitude": peticion.ubicacion.latitud,
        "longitude": peticion.ubicacion.longitud,
        "start_date": peticion.fecha_inicio.isoformat(),
        "end_date": peticion.fecha_fin.isoformat(),
        "daily": ",".join(VARIABLES_DIARIAS),
        "timezone": ZONA_HORARIA,
    }


def parsear_respuesta(datos: dict[str, Any]) -> Iterator[DiaMeteo]:
    """Convierte el JSON por columnas de Open-Meteo en dias validados.

    Args:
        datos: JSON con {"daily": {"time": [...], "temperature_2m_max": [...], ...}}.

    Yields:
        Un DiaMeteo por fecha.

    Raises:
        ValueError: Si las columnas no tienen la misma longitud que "time".
    """
    diario = datos.get("daily", {})
    fechas = diario.get("time", [])
    columnas = [diario.get(variable, []) for variable in VARIABLES_DIARIAS]
    if any(len(columna) != len(fechas) for columna in columnas):
        raise ValueError("columnas de distinta longitud en la respuesta")
    for fecha, temp_max, temp_min, precipitacion in zip(fechas, *columnas):
        yield DiaMeteo(
            fecha=fecha, temp_max=temp_max, temp_min=temp_min, precipitacion=precipitacion
        )


def comprobar_respuesta(respuesta: httpx.Response) -> None:
    """Clasifica el codigo HTTP en reintentable o error definitivo.

    Args:
        respuesta: Respuesta de httpx ya recibida.

    Raises:
        ErrorReintentable: Si el codigo es 429 o 5xx.
        ErrorApi: Si es cualquier otro codigo distinto de 200.
    """
    if respuesta.status_code in CODIGOS_REINTENTABLES:
        raise ErrorReintentable(f"HTTP {respuesta.status_code}")
    if respuesta.status_code != HTTP_OK:
        raise ErrorApi(f"HTTP {respuesta.status_code}: {respuesta.text[:MAX_CARACTERES_ERROR]}")


@retry(
    retry=retry_if_exception_type((ErrorReintentable, httpx.TimeoutException)),
    wait=wait_exponential(multiplier=1, min=ESPERA_MIN_S, max=ESPERA_MAX_S),
    stop=stop_after_attempt(MAX_INTENTOS),
    reraise=True,
)
async def pedir_meteo(cliente: httpx.AsyncClient, peticion: PeticionMeteo) -> list[DiaMeteo]:
    """Descarga la meteo diaria de una ubicacion (con reintentos).

    Args:
        cliente: Cliente HTTP asincrono (inyectado para poder simularlo en tests).
        peticion: Ubicacion y rango de fechas.

    Returns:
        Lista de dias validados.
    """
    respuesta = await cliente.get(URL_ARCHIVO, params=construir_parametros(peticion))
    comprobar_respuesta(respuesta)
    return list(parsear_respuesta(respuesta.json()))


async def pedir_con_limite(
    semaforo: asyncio.Semaphore, cliente: httpx.AsyncClient, peticion: PeticionMeteo
) -> list[DiaMeteo]:
    """Llama a pedir_meteo sin pasar de MAX_CONCURRENCIA peticiones a la vez.

    Args:
        semaforo: Semaforo compartido por todas las peticiones.
        cliente: Cliente HTTP asincrono.
        peticion: Ubicacion y rango de fechas.

    Returns:
        Lista de dias validados.
    """
    async with semaforo:
        return await pedir_meteo(cliente, peticion)


async def descargar_meteo(
    peticiones: list[PeticionMeteo],
) -> tuple[dict[str, list[DiaMeteo]], defaultdict[str, list[str]]]:
    """Lanza todas las peticiones en paralelo y separa aciertos de fallos.

    Un estado que falla no tumba a los demas (return_exceptions=True).

    Args:
        peticiones: Una peticion por estado.

    Returns:
        (resultados, fallos): resultados estado -> dias; fallos
        tipo de error -> lista de estados.
    """
    semaforo = asyncio.Semaphore(MAX_CONCURRENCIA)
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as cliente:
        tareas = [pedir_con_limite(semaforo, cliente, p) for p in peticiones]
        respuestas = await asyncio.gather(*tareas, return_exceptions=True)

    resultados: dict[str, list[DiaMeteo]] = {}
    fallos: defaultdict[str, list[str]] = defaultdict(list)
    for peticion, respuesta in zip(peticiones, respuestas):
        estado = peticion.ubicacion.estado
        if isinstance(respuesta, BaseException):
            fallos[type(respuesta).__name__].append(estado)
            logger.warning("Fallo en %s: %r", estado, respuesta)
        else:
            resultados[estado] = respuesta
    return resultados, fallos


def crear_peticiones(
    ubicaciones: list[Ubicacion], inicio: date, fin: date
) -> list[PeticionMeteo]:
    """Crea una peticion por ubicacion con el mismo rango de fechas.

    Args:
        ubicaciones: Centroides validados (uno por estado).
        inicio: Primer dia a descargar.
        fin: Ultimo dia a descargar.

    Returns:
        Una PeticionMeteo por ubicacion.
    """
    return [PeticionMeteo(ubicacion=u, fecha_inicio=inicio, fecha_fin=fin) for u in ubicaciones]


def rango_fechas(pedidos: pd.DataFrame) -> tuple[date, date]:
    """Rango que cubre desde la primera compra hasta la ultima entrega.

    Args:
        pedidos: Tabla olist_orders con fechas de compra y entrega.

    Returns:
        (fecha_inicio, fecha_fin).
    """
    compras = pd.to_datetime(pedidos[COL_COMPRA], errors="coerce")
    entregas = pd.to_datetime(pedidos[COL_ENTREGA], errors="coerce")
    return compras.min().date(), entregas.max().date()


def resultados_a_dataframe(resultados: dict[str, list[DiaMeteo]]) -> pd.DataFrame:
    """Pasa los dias validados a una tabla larga (estado, fecha, ...).

    Args:
        resultados: Estado -> lista de dias validados.

    Returns:
        DataFrame con COLUMNAS_METEO, fecha datetime y estado category.
    """
    filas = [
        {"estado": estado, **dia.model_dump()}
        for estado, dias in resultados.items()
        for dia in dias
    ]
    tabla = pd.DataFrame(filas, columns=COLUMNAS_METEO)
    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    tabla["estado"] = tabla["estado"].astype("category")
    return tabla


def guardar_meteo(tabla: pd.DataFrame, ruta: Path) -> None:
    """Guarda la tabla de meteo en Parquet (crea la carpeta si falta).

    Args:
        tabla: Salida de resultados_a_dataframe.
        ruta: Fichero .parquet de destino.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(ruta, index=False)


async def ejecutar(
    ruta_geo: Path, ruta_clientes: Path, ruta_pedidos: Path, ruta_salida: Path
) -> defaultdict[str, list[str]]:
    """Flujo completo: centroides -> peticiones -> descarga -> Parquet.

    Args:
        ruta_geo: CSV olist_geolocation.
        ruta_clientes: CSV olist_customers.
        ruta_pedidos: CSV olist_orders.
        ruta_salida: Parquet de salida.

    Returns:
        Los fallos agrupados por tipo de error.
    """
    geo = pd.read_csv(ruta_geo)
    clientes = pd.read_csv(ruta_clientes)
    pedidos = pd.read_csv(ruta_pedidos, usecols=[COL_COMPRA, COL_ENTREGA])

    ubicaciones = centroides_por_estado(geo, clientes)
    inicio, fin = rango_fechas(pedidos)
    logger.info("%d estados, de %s a %s", len(ubicaciones), inicio, fin)

    resultados, fallos = await descargar_meteo(crear_peticiones(ubicaciones, inicio, fin))
    guardar_meteo(resultados_a_dataframe(resultados), ruta_salida)
    logger.info("Guardados %d estados en %s", len(resultados), ruta_salida)
    return fallos


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada por linea de comandos.

    Args:
        argv: Argumentos de linea de comandos (None = sys.argv).
    """
    parser = argparse.ArgumentParser(description="Descarga la meteo de Open-Meteo por estado")
    parser.add_argument("--geo", type=Path, default=RUTA_GEO)
    parser.add_argument("--clientes", type=Path, default=RUTA_CLIENTES)
    parser.add_argument("--pedidos", type=Path, default=RUTA_PEDIDOS)
    parser.add_argument("--salida", type=Path, default=RUTA_SALIDA)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fallos = asyncio.run(ejecutar(args.geo, args.clientes, args.pedidos, args.salida))
    for tipo, estados in fallos.items():
        logger.warning("%s: %s", tipo, ", ".join(estados))


if __name__ == "__main__":
    main()
