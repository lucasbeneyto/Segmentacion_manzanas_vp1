"""Apertura morfológica de la máscara: erosión seguida de dilatación."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class AperturaMascara(MaskRefiner):
    """Elimina ruido pequeño y conexiones estrechas entre regiones."""

    def __init__(
        self, ksize: int = 5, forma: str = "elipse", iteraciones: int = 1, **kwargs
    ) -> None:
        super().__init__(ksize=ksize, forma=forma, iteraciones=iteraciones, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.iteraciones = iteraciones

    def apply(self, mask: Mask) -> Mask:
        # Construimos el elemento estructurante con la forma configurada.
        formas = {"elipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT}
        elemento = cv2.getStructuringElement(formas[self.forma], (self.ksize, self.ksize))
        abierta = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_OPEN, elemento, iterations=self.iteraciones
        )
        return abierta.astype(bool)
