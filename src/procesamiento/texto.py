"""Tokenizador simple compartido por el entrenamiento y la web.

La misma logica esta replicada en web/app.js (marcarNegaciones y analizarTexto):
si se cambia aqui hay que cambiarla alli. Las listas NEGADORES y PALABRAS_PUENTE
no se copian: viajan en modelo.json.
"""

import re

# letras del portugues (y castellano) en minusculas
PATRON_PALABRA: re.Pattern[str] = re.compile(r"[a-záàéíóúâêôãõçü]+")
ID_PAD: int = 0
ID_OOV: int = 1

# negaciones: "não é ruim" -> "não", "é", "não_ruim"
PREFIJO_NEGACION: str = "não_"
NEGADORES: frozenset[str] = frozenset(
    {"não", "nao", "nada", "nem", "nenhum", "nenhuma", "nunca", "sem"}
)
# palabras sin carga que se saltan entre el negador y la palabra negada
PALABRAS_PUENTE: frozenset[str] = frozenset({
    "é", "e", "foi", "era", "está", "de", "do", "da", "o", "a", "um", "uma",
    "tive", "tem", "muito", "tão",
})


def separar_palabras(texto: str) -> list[str]:
    """Pasa el texto a minusculas y lo divide en palabras.

    Args:
        texto: Texto libre de la reseña.

    Returns:
        Lista de palabras en minusculas (sin signos ni numeros).
    """
    return PATRON_PALABRA.findall(texto.lower())


def marcar_negaciones(palabras: list[str]) -> list[str]:
    """Marca con PREFIJO_NEGACION la primera palabra con contenido tras un negador.

    Las palabras puente se saltan y no se marcan. La longitud no cambia.

    Args:
        palabras: Salida de separar_palabras, longitud T.

    Returns:
        Lista nueva de longitud T (no modifica la de entrada).
    """
    marcadas = []
    negando = False
    for palabra in palabras:
        if palabra in NEGADORES:
            negando = True
            marcadas.append(palabra)
        elif negando and palabra not in PALABRAS_PUENTE:
            marcadas.append(PREFIJO_NEGACION + palabra)
            negando = False
        else:
            marcadas.append(palabra)
    return marcadas


def tokenizar(texto: str, vocabulario: dict[str, int], longitud: int) -> list[int]:
    """Convierte un texto en una secuencia de ids de longitud fija.

    Si la palabra negada ("não_ruim") no esta en el vocabulario se usa la
    original ("ruim"). Las palabras fuera del vocabulario valen ID_OOV y se
    rellena con ID_PAD por la derecha (o se recorta) hasta `longitud`.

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
    palabras = separar_palabras(texto)
    ids = [
        vocabulario.get(marcada, vocabulario.get(palabra, ID_OOV))
        for palabra, marcada in zip(palabras, marcar_negaciones(palabras))
    ]
    ids = ids[:longitud]
    return ids + [ID_PAD] * (longitud - len(ids))
