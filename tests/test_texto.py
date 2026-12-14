"""Tests del tokenizador compartido."""

import pytest

from src.procesamiento.texto import ID_OOV, ID_PAD, separar_palabras, tokenizar

VOCAB = {"<pad>": 0, "<oov>": 1, "bom": 2, "entrega": 3, "à": 4, "não": 5}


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
