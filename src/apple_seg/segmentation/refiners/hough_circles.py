"""Reconstrucción de regiones circulares mediante la transformada de Hough."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class ReconstruccionHough(MaskRefiner):
    """Completa círculos detectados que tienen apoyo en la máscara original."""

    def __init__(
        self,
        dp: float = 1.2,
        distancia_minima: int = 20,
        param2: int = 25,
        radio_minimo: int = 10,
        radio_maximo: int = 80,
        **kwargs,
    ) -> None:
        super().__init__(
            dp=dp,
            distancia_minima=distancia_minima,
            param2=param2,
            radio_minimo=radio_minimo,
            radio_maximo=radio_maximo,
            **kwargs,
        )
        self.dp = dp
        self.distancia_minima = distancia_minima
        self.param2 = param2
        self.radio_minimo = radio_minimo
        self.radio_maximo = radio_maximo

    def apply(self, mask: Mask) -> Mask:
        # Detectamos círculos a partir de los bordes de la máscara.
        imagen = mask.astype(np.uint8) * 255
        circulos = cv2.HoughCircles(
            imagen,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.distancia_minima,
            param1=100,
            param2=self.param2,
            minRadius=self.radio_minimo,
            maxRadius=self.radio_maximo,
        )
        resultado = mask.copy()
        if circulos is None:
            return resultado

        alto, ancho = mask.shape
        for circulo in circulos[0]:
            centro_x, centro_y, radio = np.round(circulo).astype(int)
            x1, x2 = max(0, centro_x - radio), min(ancho, centro_x + radio + 1)
            y1, y2 = max(0, centro_y - radio), min(alto, centro_y + radio + 1)
            if x1 >= x2 or y1 >= y2:
                continue

            # Exigimos que al menos el 35 % del círculo visible ya esté segmentado.
            disco = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.circle(disco, (centro_x - x1, centro_y - y1), radio, 1, -1)
            disco = disco.astype(bool)
            apoyo = np.count_nonzero(mask[y1:y2, x1:x2] & disco)
            if apoyo >= 0.35 * np.count_nonzero(disco):
                resultado[y1:y2, x1:x2] |= disco

        return resultado
