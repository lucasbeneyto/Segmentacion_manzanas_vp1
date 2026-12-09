"""
Realce de bordes con Diferencia de Gaussianas (DoG).

salida = imagen + alpha * (G(sigma_fino) - G(sigma_grueso)). Acentúa los
contornos, pero no deshace el desenfoque por movimiento y amplifica el ruido
y las nervaduras de las hojas: tiende a aumentar las motas de la máscara.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor

import cv2
import numpy as np

class RealceDoG(Preprocessor):
    """Realza los bordes sumando la diferencia de dos suavizados gaussianos.

    Args:
        sigma_fino: Sigma de la gaussiana estrecha.
        sigma_grueso: Sigma de la gaussiana ancha; mayor que sigma_fino.
        alpha: Ganancia del realce. Rango a barrer: 0.2 a 0.6.

    Calculamos la diferencia en `float32` para mantener los valores negativos.
    Después sumamos el realce y limitamos el resultado antes de volver a `uint8`.
    """

    def __init__(self, sigma_fino: float = 1.0, sigma_grueso: float = 2.0, alpha: float = 0.25, **kwargs) -> None:
        super().__init__(sigma_fino=sigma_fino, sigma_grueso=sigma_grueso, alpha=alpha, **kwargs)
        self.sigma_fino = sigma_fino
        self.sigma_grueso = sigma_grueso
        self.alpha = alpha

    def apply(self, image: Image) -> Image:
        # Cálculo en float para conservar las diferencias negativas entre escalas
        imagen = image.astype(np.float32)
        # Con ksize = (0, 0), OpenCV calcula el tamaño de la ventana a partir de sigma
        fina = cv2.GaussianBlur(imagen, (0, 0), self.sigma_fino)
        gruesa = cv2.GaussianBlur(imagen, (0, 0), self.sigma_grueso)
        # Salida = imagen + alpha * (gaussiana fina − gaussiana gruesa)
        realzada = imagen + self.alpha * (fina - gruesa)
        return np.clip(realzada, 0, 255).astype(np.uint8)
