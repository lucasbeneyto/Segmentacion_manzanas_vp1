"""EJEMPLO — plantilla de un preprocesador. NO forma parte del sistema final.

Este fichero existe solo para enseñar cómo se implementa un `Preprocessor`. La
técnica que aplica (sumar una constante al brillo) es deliberadamente trivial:
no es una propuesta de método para el proyecto.

Para crear un preprocesador real:
    1. Copia este fichero con el nombre del método (p. ej. `denoise.py`).
    2. Cambia el nombre de la clase.
    3. Implementa `apply` respetando el contrato (ver README, sección 4.2).
    4. Impórtalo en `main.py` y añádelo a la lista de preprocesadores de un
       experimento. No hay nada más que tocar.
"""

from __future__ import annotations

import numpy as np

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class EjemploPreprocesador(Preprocessor):
    """EJEMPLO: suma una constante al brillo de la imagen.

    Ilustra los cuatro puntos del contrato que suelen fallar:
        - los parámetros se declaran en `__init__` y se pasan a `super()`,
          para que aparezcan en el informe del experimento; `**kwargs` deja
          pasar `name` hasta la clase padre;
        - la imagen de entrada NO se modifica (se trabaja sobre una copia);
        - la salida mantiene (H, W, 3) y dtype uint8;
        - el desbordamiento se controla explícitamente (clip antes de castear).

    Args:
        delta: Cantidad sumada a cada canal, en niveles de gris [-255, 255].
    """

    def __init__(self, delta: int = 20, **kwargs) -> None:
        super().__init__(delta=delta, **kwargs)
        self.delta = delta

    def apply(self, image: Image) -> Image:
        salida = image.astype(np.int16) + self.delta
        return np.clip(salida, 0, 255).astype(np.uint8)
