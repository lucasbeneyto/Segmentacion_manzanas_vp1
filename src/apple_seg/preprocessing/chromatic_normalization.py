"""Normalización cromática (rgb normalizado).

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

(r, g, b) = (R, G, B) / (R + G + B): quita la intensidad y deja la
cromaticidad, reduciendo el efecto de las sombras sobre el color. La
invarianza es aproximada (la sombra está iluminada por el cielo, más azul).
Riesgo: en píxeles muy oscuros amplifica el ruido; los brillos quedan grises.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class NormalizacionCromatica(Preprocessor):
    """rgb normalizado, reescalado a uint8 y devuelto en orden BGR.

    Args:
        escala: Factor al volver a uint8.
        eps: Evita dividir entre cero en píxeles negros.

    Implementación prevista: NumPy en float32: image / (image.sum(axis=2, keepdims=True) + eps) * escala,
        np.clip a [0, 255] y astype(np.uint8).
    """

    def __init__(self, escala: float = 255.0, eps: float = 1e-6, **kwargs) -> None:
        super().__init__(escala=escala, eps=eps, **kwargs)
        self.escala = escala
        self.eps = eps

    def apply(self, image: Image) -> Image:
        # TODO: PENDIENTE DE IMPLEMENTAR.
        raise NotImplementedError
