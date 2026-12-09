"""
Filtro gaussiano: suavizado isotrópico.

Atenúa el ruido píxel a píxel, que en la máscara HSV aparece
como motas sueltas. Riesgo: difumina bordes; manzanas juntas pueden fundirse.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor

import cv2

class FiltroGaussiano(Preprocessor):
    """
    Suavizado gaussiano sobre los tres canales BGR.

    Args:
        ksize: Lado del kernel, impar. Rango a barrer: 3, 5, 7.
        sigma: Desviación típica. Rango a barrer: 0.8 a 2.0.
    """

    def __init__(self, ksize: int = 5, sigma: float = 1.0, **kwargs) -> None:
        super().__init__(ksize=ksize, sigma=sigma, **kwargs)
        self.ksize = ksize
        self.sigma = sigma

    def apply(self, image: Image) -> Image:
        return cv2.GaussianBlur(image, (self.ksize, self.ksize), sigmaX=self.sigma)
