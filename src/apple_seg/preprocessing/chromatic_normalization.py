"""
Normalización cromática (rgb normalizado).

(r, g, b) = (R, G, B) / (R + G + B). Al dividir por la suma de los canales,
nos quedamos con la proporción de cada color. Esto reduce el efecto de las
sombras, aunque la luz del cielo puede darles un tono más azul. En píxeles
muy oscuros se nota más el ruido y los brillos pueden quedar grises.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor

import numpy as np

class NormalizacionCromatica(Preprocessor):
    """
    rgb normalizado, reescalado a uint8 y devuelto en orden BGR.

    Args:
        escala: Factor al volver a uint8.
        eps: Evita dividir entre cero en píxeles negros.

    """

    def __init__(self, escala: float = 255.0, eps: float = 1e-6, **kwargs) -> None:
        super().__init__(escala=escala, eps=eps, **kwargs)
        self.escala = escala
        self.eps = eps

    def apply(self, image: Image) -> Image:
        imagen = image.astype(np.float32)
        # (b, g, r) = (B, G, R) / (B + G + R); eps evita dividir por cero en negro
        # Se conserva la tercera dimension para dividir los tres canales por la misma suma
        suma = imagen.sum(axis=2, keepdims=True) + self.eps
        return np.clip(imagen / suma * self.escala, 0, 255).astype(np.uint8)
