"""ETL con Pandas y NumPy sobre los datos de Olist y la meteo de Open-Meteo.

Flujo (ejecutar_etl, sin I/O):
    pedidos + clientes -> limpiar_pedidos (fechas, entregado, retraso, Pydantic)
    reseñas            -> limpiar_resenas (duplicados, comentario, Pydantic)
    items              -> agregar_items (precio, flete, n_items por pedido)
    meteo              -> preparar_meteo (huecos cortos, lluvia 7 dias previos)
    unir_tablas + anadir_meteo -> datos (una fila por reseña)
    -> resenas_modelo, serie_puntuacion_diaria, PCA y tablas de analisis

main() solo lee ficheros, llama a ejecutar_etl, imprime el informe y guarda Parquet.

Uso (desde la raiz del repo):
    python -m src.procesamiento.etl_pipeline
"""

import argparse
from collections import Counter, deque
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from src.ingesta.esquemas import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, Pedido, Resena, Ubicacion

# ---------- columnas y parametros ----------
COL_CP_GEO: str = "geolocation_zip_code_prefix"
COL_LAT: str = "geolocation_lat"
COL_LON: str = "geolocation_lng"
COL_CP_CLIENTE: str = "customer_zip_code_prefix"
COL_ESTADO_CLIENTE: str = "customer_state"

FICHEROS_OLIST: dict[str, str] = {
    "pedidos": "olist_orders_dataset.csv",
    "resenas": "olist_order_reviews_dataset.csv",
    "clientes": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
}
COLUMNAS_ID: dict[str, list[str]] = {
    "pedidos": ["order_id", "customer_id"],
    "resenas": ["review_id", "order_id"],
    "clientes": ["customer_id", "customer_unique_id"],
    "items": ["order_id", "product_id", "seller_id"],
}
RENOMBRAR_PEDIDOS: dict[str, str] = {
    "order_status": "estado_pedido",
    "order_purchase_timestamp": "fecha_compra",
    "order_delivered_customer_date": "fecha_entrega",
    "order_estimated_delivery_date": "fecha_estimada",
    COL_ESTADO_CLIENTE: "estado",
}
RENOMBRAR_RESENAS: dict[str, str] = {
    "review_comment_message": "comentario",
    "review_creation_date": "fecha_creacion",
    "review_answer_timestamp": "fecha_respuesta",
}
FECHAS_PEDIDO: list[str] = ["fecha_compra", "fecha_entrega", "fecha_estimada"]
FECHAS_RESENA: list[str] = ["fecha_creacion", "fecha_respuesta"]
COLUMNAS_PEDIDO: list[str] = [
    "order_id", "estado", "estado_pedido", *FECHAS_PEDIDO,
    "entregado", "incoherente", "dias_entrega", "dias_retraso",
]
COLUMNAS_RESENA: list[str] = [
    "review_id", "order_id", "review_score", "comentario", "tiene_comentario",
    *FECHAS_RESENA,
]
ESTADO_ENTREGADO: str = "delivered"

PUNTUACION_NEUTRA: int = 3
UMBRAL_POSITIVA: int = 4
UMBRAL_NEGATIVA: int = 2
VENTANA_LLUVIA: int = 7
VENTANA_MEDIA_MOVIL: int = 7
MAX_HUECO_SERIE: int = 7
MAX_HUECO_METEO: int = 3
VARIABLES_METEO: list[str] = ["temp_min", "temp_max", "precipitacion"]
LIMITES_RETRASO: list[float] = [-np.inf, 0, 3, 7, 14, np.inf]
ETIQUETAS_RETRASO: list[str] = ["a tiempo", "1-3 dias", "4-7 dias", "8-14 dias", ">14 dias"]
CUARTILES: int = 4
COLUMNAS_PCA: list[str] = [
    "dias_entrega", "dias_retraso", "precio_total", "flete", "n_items", "lluvia_7d",
]
COMPONENTES_PCA: int = 2
CORRELACION: list[str] = ["dias_retraso", "lluvia_7d", "temp_max_entrega", "review_score"]
SEMILLA: int = 42
TAM_MUESTRA: int = 500

RUTA_RAW: Path = Path("data/raw")
RUTA_METEO: Path = Path("data/interim/meteo_estados.parquet")
RUTA_PROCESADO: Path = Path("data/processed")
RUTA_MUESTRA: Path = Path("data/sample_data.parquet")


@dataclass
class ResultadoEtl:
    """Salidas del ETL (todo en memoria, sin I/O)."""

    datos: pd.DataFrame
    modelo: pd.DataFrame
    serie: pd.DataFrame
    tablas: dict[str, pd.DataFrame]
    metricas: dict[str, int]
    rechazos: Counter[str] = field(default_factory=Counter)


# ---------- centroides (para la ingesta de meteo) ----------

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


# ---------- validacion con Pydantic ----------

def validar_filas(
    tabla: pd.DataFrame, modelo: type[BaseModel]
) -> Iterator[tuple[Hashable, list[str]]]:
    """Valida cada fila con un modelo Pydantic (generador, fila a fila).

    Los nulos de pandas (NaN, NaT, NA) se pasan como None.

    Args:
        tabla: Tabla con al menos las columnas del modelo.
        modelo: Clase Pydantic (Resena, Pedido...).

    Yields:
        (indice, campos con error); la lista esta vacia si la fila es valida.
    """
    campos = list(modelo.model_fields)
    sub = tabla[campos].astype(object)
    registros = sub.where(sub.notna(), None).to_dict("records")
    for indice, registro in zip(tabla.index, registros):
        try:
            modelo.model_validate(registro)
        except ValidationError as error:
            yield indice, [str(e["loc"][0]) for e in error.errors()]
            continue
        yield indice, []


def filtrar_validos(
    tabla: pd.DataFrame, modelo: type[BaseModel]
) -> tuple[pd.DataFrame, Counter[str]]:
    """Se queda con las filas validas y cuenta los rechazos por campo.

    Returns:
        (copia con filas validas, Counter "Modelo.campo" -> n rechazos).
    """
    rechazos: Counter[str] = Counter()
    validos: list[Hashable] = []
    for indice, errores in validar_filas(tabla, modelo):
        if errores:
            rechazos.update(f"{modelo.__name__}.{campo}" for campo in errores)
        else:
            validos.append(indice)
    return tabla.loc[validos].copy(), rechazos


# ---------- limpieza ----------

def limpiar_pedidos(
    pedidos: pd.DataFrame, clientes: pd.DataFrame
) -> tuple[pd.DataFrame, Counter[str]]:
    """Une pedidos con el estado del cliente, parsea fechas y calcula retrasos.

    Las entregas vacias NO se imputan: se marcan con entregado=False
    (cancelados, no disponibles, en camino...). Inventar una fecha falsearia
    la relacion retraso-puntuacion. Un pedido "delivered" sin fecha se marca
    ademas como incoherente.

    Returns:
        (tabla con COLUMNAS_PEDIDO, rechazos de Pydantic).
    """
    tabla = pedidos.merge(
        clientes[["customer_id", COL_ESTADO_CLIENTE]],
        on="customer_id", how="left", validate="one_to_one",
    ).rename(columns=RENOMBRAR_PEDIDOS)
    for columna in FECHAS_PEDIDO:
        tabla[columna] = pd.to_datetime(tabla[columna], format="ISO8601", errors="coerce")

    tabla, rechazos = filtrar_validos(tabla, Pedido)
    tabla["entregado"] = tabla["fecha_entrega"].notna()
    tabla["incoherente"] = (tabla["estado_pedido"] == ESTADO_ENTREGADO) & ~tabla["entregado"]
    entrega_dia = tabla["fecha_entrega"].dt.normalize()
    tabla["dias_entrega"] = (entrega_dia - tabla["fecha_compra"].dt.normalize()).dt.days
    tabla["dias_retraso"] = (entrega_dia - tabla["fecha_estimada"].dt.normalize()).dt.days
    tabla["estado_pedido"] = tabla["estado_pedido"].astype("category")
    return tabla[COLUMNAS_PEDIDO], rechazos


def limpiar_resenas(resenas: pd.DataFrame) -> tuple[pd.DataFrame, Counter[str], int]:
    """Parsea fechas, limpia comentarios, valida y quita duplicados.

    Duplicados: un review_id repetido se queda con su primera aparicion; un
    pedido con varias reseñas se queda con la mas reciente (fecha_respuesta).

    Returns:
        (tabla con COLUMNAS_RESENA, rechazos de Pydantic, n duplicados quitados).
    """
    tabla = resenas.rename(columns=RENOMBRAR_RESENAS)
    for columna in FECHAS_RESENA:
        tabla[columna] = pd.to_datetime(tabla[columna], format="ISO8601", errors="coerce")
    comentario = tabla["comentario"].astype("string").str.strip()
    tabla["comentario"] = comentario.mask(comentario == "")

    tabla, rechazos = filtrar_validos(tabla, Resena)
    antes = len(tabla)
    tabla = tabla.drop_duplicates("review_id", keep="first")
    tabla = tabla.sort_values("fecha_respuesta").drop_duplicates("order_id", keep="last")
    duplicados = antes - len(tabla)

    tabla["review_score"] = tabla["review_score"].astype("int8")
    tabla["tiene_comentario"] = tabla["comentario"].notna()
    return tabla[COLUMNAS_RESENA].sort_index(), rechazos, duplicados


def agregar_items(items: pd.DataFrame) -> pd.DataFrame:
    """Agrega los articulos por pedido (split-apply-combine).

    Returns:
        Una fila por order_id con precio_total, flete y n_items.
    """
    return items.groupby("order_id", as_index=False).agg(
        precio_total=("price", "sum"),
        flete=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
    )


# ---------- series temporales ----------

def interpolar_huecos_cortos(serie: pd.Series, max_hueco: int) -> pd.Series:
    """Interpola linealmente solo los huecos de como mucho `max_hueco` nulos.

    interpolate(limit=n) rellenaria los n primeros nulos de un hueco largo;
    aqui un hueco largo se deja entero en NaN. Nunca se extrapola en los
    extremos (limit_area="inside").

    Args:
        serie: Serie con un valor por paso (ej. un dia), forma (T,).
        max_hueco: Longitud maxima de hueco que se rellena.

    Returns:
        Nueva serie con los huecos cortos interpolados.
    """
    es_nulo = serie.isna()
    grupo = (~es_nulo).cumsum()  # cada hueco comparte grupo con el valor anterior
    longitud_hueco = es_nulo.groupby(grupo).transform("sum")
    interpolada = serie.interpolate(method="linear", limit_area="inside")
    rellenar = es_nulo & (longitud_hueco <= max_hueco)
    return serie.where(~rellenar, interpolada)


def media_movil(valores: Iterable[float], ventana: int) -> Iterator[float]:
    """Media movil con una deque de tamaño fijo (generador).

    Equivale a pd.Series.rolling(ventana).mean(): NaN hasta llenar la
    ventana y NaN si algun valor de la ventana es NaN.

    Args:
        valores: Secuencia de numeros, forma (T,).
        ventana: Numero de valores por media (>= 1).

    Yields:
        Una media por valor de entrada.

    Raises:
        ValueError: Si la ventana es menor que 1.
    """
    if ventana < 1:
        raise ValueError("la ventana debe ser >= 1")
    ultimos: deque[float] = deque(maxlen=ventana)
    for valor in valores:
        ultimos.append(float(valor))
        yield sum(ultimos) / ventana if len(ultimos) == ventana else float("nan")


def preparar_meteo(meteo: pd.DataFrame) -> pd.DataFrame:
    """Rellena huecos cortos y calcula la lluvia de los 7 dias previos.

    lluvia_7d del dia D = precipitacion de D-7 a D-1 (rolling + shift(1)),
    sin incluir el propio dia de entrega.

    Returns:
        Tabla (estado, fecha, lluvia_7d, temp_max).
    """
    tabla = meteo.copy()
    tabla["estado"] = tabla["estado"].astype(str)
    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    tabla = tabla.sort_values(["estado", "fecha"]).reset_index(drop=True)
    por_estado = tabla.groupby("estado")
    for variable in VARIABLES_METEO:
        tabla[variable] = por_estado[variable].transform(
            lambda s: interpolar_huecos_cortos(s, MAX_HUECO_METEO)
        )
    tabla["lluvia_7d"] = tabla.groupby("estado")["precipitacion"].transform(
        lambda s: s.rolling(VENTANA_LLUVIA).sum().shift(1)
    )
    return tabla[["estado", "fecha", "lluvia_7d", "temp_max"]]


def serie_puntuacion_diaria(datos: pd.DataFrame) -> pd.DataFrame:
    """Puntuacion media diaria por estado, con huecos cortos interpolados.

    Cada estado se completa con todos los dias entre su primera y su ultima
    reseña; los dias sin reseñas quedan NaN y se interpolan si el hueco es
    de como mucho MAX_HUECO_SERIE dias.

    Returns:
        Tabla (estado, fecha, puntuacion_media, interpolado, media_movil_7d).
    """
    dia = datos["fecha_creacion"].dt.normalize().rename("fecha")
    medias = datos.groupby([datos["estado"].astype(str), dia])["review_score"].mean()
    trozos = []
    for estado, serie in medias.groupby(level=0):
        serie = serie.droplevel(0)
        dias = pd.date_range(serie.index.min(), serie.index.max(), freq="D")
        completa = serie.reindex(dias)
        rellena = interpolar_huecos_cortos(completa, MAX_HUECO_SERIE)
        trozos.append(pd.DataFrame({
            "estado": estado,
            "fecha": dias,
            "puntuacion_media": rellena.to_numpy(),
            "interpolado": (completa.isna() & rellena.notna()).to_numpy(),
            "media_movil_7d": list(media_movil(rellena.to_numpy(), VENTANA_MEDIA_MOVIL)),
        }))
    tabla = pd.concat(trozos, ignore_index=True)
    tabla["estado"] = tabla["estado"].astype("category")
    return tabla


# ---------- union ----------

def unir_tablas(
    resenas: pd.DataFrame, pedidos: pd.DataFrame, items: pd.DataFrame
) -> pd.DataFrame:
    """Une reseñas, pedidos e items (validate detecta duplicados inesperados)."""
    datos = resenas.merge(pedidos, on="order_id", how="inner", validate="one_to_one")
    return datos.merge(items, on="order_id", how="left", validate="many_to_one")


def anadir_meteo(datos: pd.DataFrame, meteo: pd.DataFrame) -> pd.DataFrame:
    """Añade lluvia_7d y temp_max del dia de entrega (estado, dia de entrega).

    La fecha de entrega se normaliza a dia antes del merge. Los no
    entregados y las entregas fuera del rango de meteo quedan en NaN.
    """
    tabla = datos.copy()
    tabla["fecha_entrega_dia"] = tabla["fecha_entrega"].dt.normalize()
    tabla["estado"] = tabla["estado"].astype(str)
    meteo_dia = meteo.rename(columns={"fecha": "fecha_entrega_dia", "temp_max": "temp_max_entrega"})
    tabla = tabla.merge(meteo_dia, on=["estado", "fecha_entrega_dia"], how="left",
                        validate="many_to_one")
    tabla["estado"] = tabla["estado"].astype("category")
    return tabla


def clasificar_retraso(dias_retraso: pd.Series) -> pd.Series:
    """Agrupa los dias de retraso en clases (category ordenada)."""
    return pd.cut(dias_retraso, bins=LIMITES_RETRASO, labels=ETIQUETAS_RETRASO)


def resenas_modelo(datos: pd.DataFrame) -> pd.DataFrame:
    """Dataset del modelo: solo reseñas con comentario y sin puntuacion 3.

    etiqueta = 1 si review_score >= 4 (positiva), 0 si <= 2 (negativa).

    Returns:
        Tabla (review_id, texto, review_score, estado, etiqueta).
    """
    filtro = datos["tiene_comentario"] & (datos["review_score"] != PUNTUACION_NEUTRA)
    modelo = datos.loc[filtro, ["review_id", "comentario", "review_score", "estado"]].copy()
    modelo = modelo.rename(columns={"comentario": "texto"}).reset_index(drop=True)
    modelo["etiqueta"] = (modelo["review_score"] >= UMBRAL_POSITIVA).astype("int8")
    return modelo


def muestra_estratificada(
    modelo: pd.DataFrame, tamano: int = TAM_MUESTRA, semilla: int = SEMILLA
) -> pd.DataFrame:
    """Muestra pequeña que respeta la proporcion de cada etiqueta.

    Returns:
        Aproximadamente `tamano` filas (todas si hay menos).
    """
    fraccion = min(1.0, tamano / max(len(modelo), 1))
    return (
        modelo.groupby("etiqueta", group_keys=False)
        .sample(frac=fraccion, random_state=semilla)
        .reset_index(drop=True)
    )


# ---------- PCA con SVD ----------

def estandarizar(matriz: np.ndarray) -> np.ndarray:
    """Centra y escala cada columna (broadcasting).

    Args:
        matriz: Datos de forma (N, F).

    Returns:
        Matriz (N, F) con media 0 y desviacion 1 por columna.

    Raises:
        ValueError: Si alguna columna es constante (desviacion 0).
    """
    media = matriz.mean(axis=0)  # (F,)
    desviacion = matriz.std(axis=0)  # (F,)
    if np.any(desviacion == 0):
        raise ValueError("hay columnas constantes: no se pueden estandarizar")
    return (matriz - media) / desviacion


def pca_svd(matriz: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA mediante np.linalg.svd sobre los datos estandarizados.

    Xs = U S Vt; las filas de Vt son las direcciones principales y la
    varianza explicada de cada componente es S^2 / sum(S^2).

    Args:
        matriz: Datos de forma (N, F).
        k: Numero de componentes (1 <= k <= F).

    Returns:
        (proyeccion (N, k), componentes (k, F), varianza_explicada (F,)).

    Raises:
        ValueError: Si k esta fuera de rango.
    """
    if not 1 <= k <= matriz.shape[1]:
        raise ValueError(f"k debe estar entre 1 y {matriz.shape[1]}")
    estandar = estandarizar(matriz)
    _, valores_singulares, vt = np.linalg.svd(estandar, full_matrices=False)
    varianza = valores_singulares**2 / np.sum(valores_singulares**2)
    componentes = vt[:k]
    return estandar @ componentes.T, componentes, varianza


def matriz_pca(datos: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Matriz numerica de los pedidos entregados sin nulos.

    Returns:
        (matriz (N, F) con COLUMNAS_PCA, filas descartadas por nulos).
    """
    entregados = datos.loc[datos["entregado"], COLUMNAS_PCA]
    completos = entregados.dropna()
    return completos.to_numpy(dtype=float), len(entregados) - len(completos)


# ---------- analisis ----------

def porcentaje(mascara: pd.Series) -> float:
    """Porcentaje de valores True."""
    return float(mascara.mean() * 100)


def tablas_analisis(datos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tablas clima-retraso-puntuacion (groupby: split-apply-combine)."""
    negativa = datos["review_score"] <= UMBRAL_NEGATIVA
    con_retraso = datos["dias_retraso"] > 0
    tabla = datos.assign(negativa=negativa, con_retraso=con_retraso)

    por_retraso = tabla.groupby("clase_retraso", observed=True).agg(
        puntuacion_media=("review_score", "mean"),
        pct_negativas=("negativa", porcentaje),
        pedidos=("review_score", "size"),
    )

    entregados = tabla.loc[tabla["entregado"] & tabla["lluvia_7d"].notna()].copy()
    entregados["cuartil_lluvia_7d"] = pd.qcut(
        entregados["lluvia_7d"], CUARTILES, duplicates="drop"
    )
    por_lluvia = entregados.groupby("cuartil_lluvia_7d", observed=True).agg(
        pct_con_retraso=("con_retraso", porcentaje),
        retraso_medio=("dias_retraso", "mean"),
        puntuacion_media=("review_score", "mean"),
        pedidos=("review_score", "size"),
    )

    por_estado = tabla.groupby("estado", observed=True).agg(
        puntuacion_media=("review_score", "mean"),
        pct_con_retraso=("con_retraso", porcentaje),
        pct_no_entregado=("entregado", lambda s: porcentaje(~s)),
        pedidos=("review_score", "size"),
    ).sort_values("pedidos", ascending=False)

    por_entrega = tabla.groupby("entregado").agg(
        puntuacion_media=("review_score", "mean"),
        pct_negativas=("negativa", porcentaje),
        pedidos=("review_score", "size"),
    )

    correlacion = tabla[CORRELACION].corr(method="spearman")

    matriz, _ = matriz_pca(tabla)
    _, componentes, varianza = pca_svd(matriz, COMPONENTES_PCA)
    nombres = [f"PC{i + 1}" for i in range(COMPONENTES_PCA)]
    pca_pesos = pd.DataFrame(componentes.T, index=COLUMNAS_PCA, columns=nombres)
    pca_varianza = pd.DataFrame(
        {"varianza_explicada": varianza, "acumulada": np.cumsum(varianza)},
        index=[f"PC{i + 1}" for i in range(len(varianza))],
    )

    return {
        "puntuacion_por_retraso": por_retraso,
        "retraso_por_lluvia_7d": por_lluvia,
        "por_estado": por_estado,
        "entregado_vs_no": por_entrega,
        "correlacion_spearman": correlacion,
        "pca_varianza": pca_varianza,
        "pca_pesos": pca_pesos,
    }


# ---------- orquestacion ----------

def ejecutar_etl(tablas: dict[str, pd.DataFrame], meteo: pd.DataFrame) -> ResultadoEtl:
    """ETL completo en memoria (sin leer ni escribir ficheros).

    Args:
        tablas: Tablas de Olist con las claves de FICHEROS_OLIST.
        meteo: Tabla larga de meteo (estado, fecha, temp_min, temp_max, precipitacion).

    Returns:
        ResultadoEtl con datos, dataset del modelo, serie, tablas y metricas.
    """
    pedidos, rechazos_pedidos = limpiar_pedidos(tablas["pedidos"], tablas["clientes"])
    resenas, rechazos_resenas, duplicados = limpiar_resenas(tablas["resenas"])
    items = agregar_items(tablas["items"])

    datos = unir_tablas(resenas, pedidos, items)
    datos = anadir_meteo(datos, preparar_meteo(meteo))
    datos["clase_retraso"] = clasificar_retraso(datos["dias_retraso"])

    modelo = resenas_modelo(datos)
    serie = serie_puntuacion_diaria(datos)
    _, descartadas_pca = matriz_pca(datos)
    huecos = serie["puntuacion_media"].isna()

    metricas = {
        "resenas_leidas": len(tablas["resenas"]),
        "pedidos_leidos": len(tablas["pedidos"]),
        "duplicados_quitados": duplicados,
        "filas_datos": len(datos),
        "no_entregados": int((~datos["entregado"]).sum()),
        "incoherentes_delivered_sin_fecha": int(datos["incoherente"].sum()),
        "sin_comentario": int((~datos["tiene_comentario"]).sum()),
        "neutras_excluidas_modelo": int(
            (datos["tiene_comentario"] & (datos["review_score"] == PUNTUACION_NEUTRA)).sum()
        ),
        "filas_modelo": len(modelo),
        "positivas_modelo": int(modelo["etiqueta"].sum()),
        "entregas_fuera_rango_meteo": int(
            (datos["entregado"] & datos["lluvia_7d"].isna()).sum()
        ),
        "descartadas_pca_por_nulos": descartadas_pca,
        "dias_serie": len(serie),
        "dias_interpolados": int(serie["interpolado"].sum()),
        "dias_sin_dato_hueco_largo": int(huecos.sum()),
    }
    return ResultadoEtl(
        datos=datos, modelo=modelo, serie=serie, tablas=tablas_analisis(datos),
        metricas=metricas, rechazos=rechazos_pedidos + rechazos_resenas,
    )


def generar_informe(resultado: ResultadoEtl) -> str:
    """Texto legible con las metricas, los rechazos y las tablas de analisis."""
    lineas = ["=== METRICAS ==="]
    lineas += [f"{nombre:36s} {valor:>8d}" for nombre, valor in resultado.metricas.items()]
    lineas.append("\n=== RECHAZADOS POR PYDANTIC (campo) ===")
    if resultado.rechazos:
        lineas += [f"{campo:36s} {n:>8d}" for campo, n in resultado.rechazos.most_common()]
    else:
        lineas.append("ninguno")
    for nombre, tabla in resultado.tablas.items():
        lineas.append(f"\n=== {nombre.upper()} ===")
        lineas.append(tabla.round(3).to_string())
    return "\n".join(lineas)


def cargar_tablas(carpeta: Path) -> dict[str, pd.DataFrame]:
    """Lee los CSV de Olist que usa el ETL.

    Los ids se leen como texto: un id hexadecimal solo con digitos
    ("000...01") se convertiria en numero y no casaria en los merges.
    """
    return {
        nombre: pd.read_csv(
            carpeta / fichero, dtype={col: "string" for col in COLUMNAS_ID[nombre]}
        )
        for nombre, fichero in FICHEROS_OLIST.items()
    }


def guardar_parquet(tabla: pd.DataFrame, ruta: Path) -> None:
    """Guarda una tabla en Parquet creando la carpeta si falta."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(ruta, index=False)


def main(argv: list[str] | None = None) -> None:
    """Orquesta: lee, ejecuta el ETL, imprime el informe y guarda Parquet."""
    parser = argparse.ArgumentParser(description="ETL de Olist + meteo")
    parser.add_argument("--raw", type=Path, default=RUTA_RAW)
    parser.add_argument("--meteo", type=Path, default=RUTA_METEO)
    parser.add_argument("--salida", type=Path, default=RUTA_PROCESADO)
    parser.add_argument("--muestra", type=Path, default=RUTA_MUESTRA)
    args = parser.parse_args(argv)

    resultado = ejecutar_etl(cargar_tablas(args.raw), pd.read_parquet(args.meteo))
    print(generar_informe(resultado))

    guardar_parquet(resultado.datos, args.salida / "pedidos_enriquecidos.parquet")
    guardar_parquet(resultado.modelo, args.salida / "resenas_modelo.parquet")
    guardar_parquet(resultado.serie, args.salida / "serie_puntuacion_estado.parquet")
    guardar_parquet(muestra_estratificada(resultado.modelo), args.muestra)


if __name__ == "__main__":
    main()
