"""
Realce de bordes con Diferencia de Gaussianas (DoG).

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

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
    """Realce de bordes sumando una DoG de baja ganancia.

    Args:
        sigma_fino: Sigma de la gaussiana estrecha.
        sigma_grueso: Sigma de la gaussiana ancha; mayor que sigma_fino.
        alpha: Ganancia del realce. Rango a barrer: 0.2 a 0.6.

    Implementación prevista: dos cv2.GaussianBlur en float32, resta, suma ponderada con la imagen
        y np.clip antes de volver a uint8.
    """

    def __init__(self, sigma_fino: float = 1.0, sigma_grueso: float = 2.0, alpha: float = 0.25, **kwargs) -> None:
        super().__init__(sigma_fino=sigma_fino, sigma_grueso=sigma_grueso, alpha=alpha, **kwargs)
        self.sigma_fino = sigma_fino
        self.sigma_grueso = sigma_grueso
        self.alpha = alpha

    def apply(self, image: Image) -> Image:
        imagen = image.astype(np.float32)
        # ksize (0, 0): OpenCV calcula el tamaño de la ventana a partir de sigma.
        fina = cv2.GaussianBlur(imagen, (0, 0), self.sigma_fino)
        gruesa = cv2.GaussianBlur(imagen, (0, 0), self.sigma_grueso)
        realzada = imagen + self.alpha * (fina - gruesa)
        return np.clip(realzada, 0, 255).astype(np.uint8)
