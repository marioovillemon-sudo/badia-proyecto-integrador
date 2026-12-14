"""Diagnostico de hardware y versiones de librerias.

Comprueba si hay aceleracion (CUDA / MPS / CPU) y guarda las versiones
de las librerias principales en diagnostico.json.
"""

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

LIBRERIAS: list[str] = [
    "numpy", "pandas", "pyarrow", "pydantic", "httpx", "tenacity",
    "tensorflow", "tensorflowjs", "pytest", "mypy",
]
SALIDA: Path = Path("diagnostico.json")


def versiones_librerias(nombres: list[str]) -> dict[str, str]:
    """Devuelve la version instalada de cada libreria.

    Args:
        nombres: Nombres de los paquetes a consultar.

    Returns:
        Diccionario nombre -> version ("no instalada" si falta).
    """
    resultado: dict[str, str] = {}
    for nombre in nombres:
        try:
            resultado[nombre] = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            resultado[nombre] = "no instalada"
    return resultado


def detectar_acelerador() -> dict[str, str]:
    """Detecta el dispositivo disponible para TensorFlow.

    Returns:
        Diccionario con el dispositivo y una nota explicativa.
    """
    sistema = platform.system()
    try:
        import tensorflow as tf
    except ImportError:
        return {"dispositivo": "desconocido", "nota": "TensorFlow no instalado"}

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        # en macOS con tensorflow-metal la GPU es MPS
        tipo = "MPS" if sistema == "Darwin" else "CUDA"
        return {"dispositivo": tipo, "nota": f"{len(gpus)} GPU detectada(s)"}

    nota = "Sin GPU, se entrena en CPU"
    if sistema == "Windows":
        # desde TF 2.11 no hay soporte GPU nativo en Windows
        nota = ("Windows nativo: TensorFlow >= 2.11 no usa GPU (CUDA). "
                "Para GPU habria que usar WSL2. Se entrena en CPU.")
    return {"dispositivo": "CPU", "nota": nota}


def main() -> None:
    """Imprime el diagnostico y lo guarda en JSON."""
    informe = {
        "python": sys.version.split()[0],
        "sistema": f"{platform.system()} {platform.release()}",
        "acelerador": detectar_acelerador(),
        "librerias": versiones_librerias(LIBRERIAS),
    }
    print(json.dumps(informe, indent=2, ensure_ascii=False))
    SALIDA.write_text(json.dumps(informe, indent=2), encoding="utf-8")
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
