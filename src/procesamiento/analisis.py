"""Analisis exploratorio y PCA sobre la tabla ya limpia del ETL.

No lee ni escribe ficheros: recibe la tabla `datos` de ejecutar_etl
(una fila por reseña) y devuelve tablas de Pandas y matrices de NumPy.

    analisis_retraso / analisis_lluvia / analisis_estado / analisis_entrega
        -> groupby (split-apply-combine)
    matriz_pca -> estandarizar -> pca_svd (np.linalg.svd)
"""

import numpy as np
import pandas as pd

# ---------- parametros ----------
UMBRAL_NEGATIVA: int = 2
CUARTILES: int = 4
COLUMNAS_PCA: list[str] = [
    "dias_entrega", "dias_retraso", "precio_total", "flete", "n_items", "lluvia_7d",
]
COMPONENTES_PCA: int = 2
CORRELACION: list[str] = ["dias_retraso", "lluvia_7d", "temp_max_entrega", "review_score"]
FACTOR_PORCENTAJE: float = 100.0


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
        (proyeccion (N, k), componentes (k, F), varianza_explicada (min(N, F),)).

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

    Args:
        datos: Tabla del ETL con "entregado" y las COLUMNAS_PCA.

    Returns:
        (matriz (N, F) con F = len(COLUMNAS_PCA), filas descartadas por nulos).
    """
    entregados = datos.loc[datos["entregado"], COLUMNAS_PCA]
    completos = entregados.dropna()
    return completos.to_numpy(dtype=float), len(entregados) - len(completos)


def analisis_pca(datos: pd.DataFrame, k: int = COMPONENTES_PCA) -> dict[str, pd.DataFrame]:
    """Varianza explicada y pesos de las k primeras componentes.

    Args:
        datos: Tabla del ETL.
        k: Numero de componentes a mostrar.

    Returns:
        {"pca_varianza": (min(N, F), 2), "pca_pesos": (F, k)} como DataFrames.
    """
    matriz, _ = matriz_pca(datos)
    _, componentes, varianza = pca_svd(matriz, k)
    pesos = pd.DataFrame(
        componentes.T, index=COLUMNAS_PCA, columns=[f"PC{i + 1}" for i in range(k)]
    )
    tabla_varianza = pd.DataFrame(
        {"varianza_explicada": varianza, "acumulada": np.cumsum(varianza)},
        index=[f"PC{i + 1}" for i in range(len(varianza))],
    )
    return {"pca_varianza": tabla_varianza, "pca_pesos": pesos}


# ---------- tablas con groupby ----------

def porcentaje(mascara: pd.Series) -> float:
    """Porcentaje de valores True.

    Args:
        mascara: Serie booleana.

    Returns:
        Porcentaje entre 0 y 100.
    """
    return float(mascara.mean() * FACTOR_PORCENTAJE)


def marcar_negativas_y_retraso(datos: pd.DataFrame) -> pd.DataFrame:
    """Copia con las columnas booleanas "negativa" y "con_retraso".

    Args:
        datos: Tabla del ETL con review_score y dias_retraso.

    Returns:
        Nueva tabla (assign no modifica la original).
    """
    return datos.assign(
        negativa=datos["review_score"] <= UMBRAL_NEGATIVA,
        con_retraso=datos["dias_retraso"] > 0,
    )


def analisis_retraso(tabla: pd.DataFrame) -> pd.DataFrame:
    """Puntuacion media y % de negativas por clase de retraso.

    Args:
        tabla: Salida de marcar_negativas_y_retraso.

    Returns:
        Una fila por clase_retraso.
    """
    return tabla.groupby("clase_retraso", observed=True).agg(
        puntuacion_media=("review_score", "mean"),
        pct_negativas=("negativa", porcentaje),
        pedidos=("review_score", "size"),
    )


def analisis_lluvia(tabla: pd.DataFrame, cuartiles: int = CUARTILES) -> pd.DataFrame:
    """Retraso y puntuacion por cuartil de lluvia de los 7 dias previos.

    Args:
        tabla: Salida de marcar_negativas_y_retraso.
        cuartiles: Numero de grupos de pd.qcut.

    Returns:
        Una fila por cuartil (solo pedidos entregados con lluvia_7d).
    """
    entregados = tabla.loc[tabla["entregado"] & tabla["lluvia_7d"].notna()].copy()
    entregados["cuartil_lluvia_7d"] = pd.qcut(
        entregados["lluvia_7d"], cuartiles, duplicates="drop"
    )
    return entregados.groupby("cuartil_lluvia_7d", observed=True).agg(
        pct_con_retraso=("con_retraso", porcentaje),
        retraso_medio=("dias_retraso", "mean"),
        puntuacion_media=("review_score", "mean"),
        pedidos=("review_score", "size"),
    )


def analisis_estado(tabla: pd.DataFrame) -> pd.DataFrame:
    """Puntuacion, retraso y no entregados por estado.

    Args:
        tabla: Salida de marcar_negativas_y_retraso.

    Returns:
        Una fila por estado, de mas a menos pedidos.
    """
    return tabla.groupby("estado", observed=True).agg(
        puntuacion_media=("review_score", "mean"),
        pct_con_retraso=("con_retraso", porcentaje),
        pct_no_entregado=("entregado", lambda s: porcentaje(~s)),
        pedidos=("review_score", "size"),
    ).sort_values("pedidos", ascending=False)


def analisis_entrega(tabla: pd.DataFrame) -> pd.DataFrame:
    """Compara reseñas de pedidos entregados y no entregados.

    Args:
        tabla: Salida de marcar_negativas_y_retraso.

    Returns:
        Una fila por valor de "entregado" (False / True).
    """
    return tabla.groupby("entregado").agg(
        puntuacion_media=("review_score", "mean"),
        pct_negativas=("negativa", porcentaje),
        pedidos=("review_score", "size"),
    )


def tablas_analisis(datos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Todas las tablas clima-retraso-puntuacion y la PCA.

    Args:
        datos: Tabla del ETL (una fila por reseña).

    Returns:
        Diccionario nombre -> DataFrame, en el orden del informe.
    """
    tabla = marcar_negativas_y_retraso(datos)
    return {
        "puntuacion_por_retraso": analisis_retraso(tabla),
        "retraso_por_lluvia_7d": analisis_lluvia(tabla),
        "por_estado": analisis_estado(tabla),
        "entregado_vs_no": analisis_entrega(tabla),
        "correlacion_spearman": tabla[CORRELACION].corr(method="spearman"),
        **analisis_pca(datos),
    }
