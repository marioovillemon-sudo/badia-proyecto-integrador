"""Tests del tokenizador compartido."""

import pytest

from src.procesamiento.texto import (
    ID_OOV, ID_PAD, marcar_negaciones, separar_palabras, tokenizar,
)

VOCAB = {"<pad>": 0, "<oov>": 1, "bom": 2, "entrega": 3, "à": 4, "não": 5, "ruim": 6, "não_bom": 7}


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("", []),
        ("   ", []),
        ("Bom!!", ["bom"]),
        ("Entrega à tempo, NÃO 10/10", ["entrega", "à", "tempo", "não"]),
    ],
)
def test_separar_palabras(texto: str, esperado: list[str]) -> None:
    # Act
    resultado = separar_palabras(texto)
    # Assert
    assert resultado == esperado


@pytest.mark.parametrize(
    "texto, longitud, esperado",
    [
        ("", 3, [ID_PAD, ID_PAD, ID_PAD]),
        ("bom", 3, [2, ID_PAD, ID_PAD]),
        ("bom xyz", 2, [2, ID_OOV]),
        ("bom entrega à não", 2, [2, 3]),
        ("não bom", 2, [5, 7]),    # usa el token negado
        ("não ruim", 2, [5, 6]),   # "não_ruim" no esta: usa "ruim"
        ("não xyz", 2, [5, ID_OOV]),
        ("constructor", 1, [ID_OOV]),
    ],
)
def test_tokenizar(texto: str, longitud: int, esperado: list[int]) -> None:
    # Act
    ids = tokenizar(texto, VOCAB, longitud)
    # Assert
    assert ids == esperado
    assert len(ids) == longitud


@pytest.mark.parametrize("longitud", [0, -1])
def test_tokenizar_longitud_invalida(longitud: int) -> None:
    with pytest.raises(ValueError):
        tokenizar("bom", VOCAB, longitud)


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("", []),
        ("muito bom", ["muito", "bom"]),                       # sin negador
        ("Não é ruim", ["não", "é", "não_ruim"]),              # salta la palabra puente
        ("Nada de ruim, recomendo", ["nada", "de", "não_ruim", "recomendo"]),
        ("Não tive nenhum problema", ["não", "tive", "nenhum", "não_problema"]),
        ("produto bom, não", ["produto", "bom", "não"]),       # negador al final
        ("não é", ["não", "é"]),                               # solo puente detras
    ],
)
def test_marcar_negaciones(texto: str, esperado: list[str]) -> None:
    # Arrange
    palabras = separar_palabras(texto)
    original = palabras.copy()
    # Act
    marcadas = marcar_negaciones(palabras)
    # Assert
    assert marcadas == esperado
    assert palabras == original  # no modifica la entrada
