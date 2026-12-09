"""Cierre morfológico de la máscara: dilatación seguida de erosión."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class CierreMascara(MaskRefiner):
    """Rellena huecos pequeños y conecta fragmentos próximos."""

    def __init__(
        self, ksize: int = 7, forma: str = "elipse", iteraciones: int = 1, **kwargs
    ) -> None:
        super().__init__(ksize=ksize, forma=forma, iteraciones=iteraciones, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.iteraciones = iteraciones

    def apply(self, mask: Mask) -> Mask:
        # Construimos el elemento estructurante con la forma configurada.
        formas = {"elipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT}
        elemento = cv2.getStructuringElement(formas[self.forma], (self.ksize, self.ksize))
        cerrada = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_CLOSE, elemento, iterations=self.iteraciones
        )
        return cerrada.astype(bool)
