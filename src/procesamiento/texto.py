"""Tokenizador simple compartido por el entrenamiento y la web.

La misma logica esta replicada en web/app.js (funcion tokenizar):
si se cambia aqui hay que cambiarla alli.
"""

import re

# letras del portugues (y castellano) en minusculas
PATRON_PALABRA: re.Pattern[str] = re.compile(r"[a-záàéíóúâêôãõçü]+")
ID_PAD: int = 0
ID_OOV: int = 1


def separar_palabras(texto: str) -> list[str]:
    """Pasa el texto a minusculas y lo divide en palabras.

    Args:
        texto: Texto libre de la reseña.

    Returns:
        Lista de palabras en minusculas (sin signos ni numeros).
    """
    return PATRON_PALABRA.findall(texto.lower())


def tokenizar(texto: str, vocabulario: dict[str, int], longitud: int) -> list[int]:
    """Convierte un texto en una secuencia de ids de longitud fija.

    Las palabras fuera del vocabulario valen ID_OOV y se rellena con ID_PAD
    por la derecha (o se recorta) hasta `longitud`.

    Args:
        texto: Texto libre de la reseña.
        vocabulario: Diccionario palabra -> id.
        longitud: Longitud final de la secuencia (> 0).

    Returns:
        Lista de `longitud` enteros, forma (L,).

    Raises:
        ValueError: Si longitud no es positiva.
    """
    if longitud <= 0:
        raise ValueError("longitud debe ser mayor que 0")
    ids = [vocabulario.get(p, ID_OOV) for p in separar_palabras(texto)]
    ids = ids[:longitud]
    return ids + [ID_PAD] * (longitud - len(ids))
