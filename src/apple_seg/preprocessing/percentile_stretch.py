"""
Estiramiento de contraste por percentiles en canales de Lab.

En cada imagen, el percentil p_min pasa a 0 y el p_max a 255, con
reparto lineal entre medias. Pensado para a* y b*, donde se separan hoja y
fruta. No cambia la partición de Otsu (es lineal) y perjudica a un umbral
fijo (cada imagen se estira distinto); puede influir en K-means y Mean Shift.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor

import cv2
import numpy as np

_CANAL = {"L": 0, "a": 1, "b": 2}

class EstiramientoPercentiles(Preprocessor):
    """Estiramiento lineal por percentiles de los canales indicados de Lab.

    Args:
        p_min: Percentil inferior. Rango a barrer: 1, 2, 5.
        p_max: Percentil superior. Rango a barrer: 95, 98, 99.
        canales: Canales de Lab a estirar, entre "L", "a" y "b".
    """

    def __init__(self, p_min: float = 2.0, p_max: float = 98.0, canales: tuple[str, ...] = ("a", "b"), **kwargs) -> None:
        super().__init__(p_min=p_min, p_max=p_max, canales=canales, **kwargs)
        self.p_min = p_min
        self.p_max = p_max
        self.canales = canales

    def apply(self, image: Image) -> Image:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Límites de contraste por canal y por imagen
        for nombre in self.canales:
            canal = lab[..., _CANAL[nombre]]
            bajo, alto = np.percentile(canal, [self.p_min, self.p_max])
            # Si los percentiles coinciden, se deja el canal intacto para no dividir entre cero
            if alto > bajo:
                lab[..., _CANAL[nombre]] = (canal - bajo) / (alto - bajo) * 255
        # Saturacion fuera del rango de percentiles antes de volver a uint8
        lab = np.clip(lab, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
