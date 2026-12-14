"""ETL con Pandas y NumPy sobre los datos de Olist.

De momento: centroide de clientes por estado para pedir la meteo.
"""

import pandas as pd

from src.ingesta.esquemas import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, Ubicacion

COL_CP_GEO: str = "geolocation_zip_code_prefix"
COL_LAT: str = "geolocation_lat"
COL_LON: str = "geolocation_lng"
COL_CP_CLIENTE: str = "customer_zip_code_prefix"
COL_ESTADO_CLIENTE: str = "customer_state"


def filtrar_dentro_de_brasil(geo: pd.DataFrame) -> pd.DataFrame:
    """Descarta los puntos fuera de los limites de Brasil.

    Usa los mismos limites que el esquema Ubicacion.

    Args:
        geo: Tabla olist_geolocation con columnas de latitud y longitud.

    Returns:
        Copia con solo las filas dentro de los limites.
    """
    dentro = geo[COL_LAT].between(LAT_MIN, LAT_MAX) & geo[COL_LON].between(LON_MIN, LON_MAX)
    return geo.loc[dentro].copy()


def centroides_por_estado(geo: pd.DataFrame, clientes: pd.DataFrame) -> list[Ubicacion]:
    """Calcula el centroide (mediana) de los clientes de cada estado.

    1. Quita puntos fuera de Brasil.
    2. Mediana de coordenadas por prefijo de CP (groupby).
    3. Asigna coordenadas a cada cliente (merge).
    4. Mediana por estado: pesa mas donde hay mas clientes.

    Args:
        geo: Tabla olist_geolocation.
        clientes: Tabla olist_customers.

    Returns:
        Una Ubicacion validada por estado, ordenadas por sigla.
    """
    geo_ok = filtrar_dentro_de_brasil(geo)
    por_cp = geo_ok.groupby(COL_CP_GEO)[[COL_LAT, COL_LON]].median()
    con_coordenadas = clientes.merge(
        por_cp, left_on=COL_CP_CLIENTE, right_index=True, how="inner"
    )
    por_estado = con_coordenadas.groupby(COL_ESTADO_CLIENTE)[[COL_LAT, COL_LON]].median()
    return [
        Ubicacion(estado=str(estado), latitud=float(fila[COL_LAT]), longitud=float(fila[COL_LON]))
        for estado, fila in por_estado.sort_index().iterrows()
    ]
