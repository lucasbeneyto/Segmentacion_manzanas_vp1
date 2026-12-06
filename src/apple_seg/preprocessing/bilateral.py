"""Filtro bilateral: suavizado que preserva bordes.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Promedia solo vecinos cercanos en posición y en color: limpia la textura
de las hojas y el ruido del vídeo sin difuminar el contorno de las manzanas.
Riesgo: con sigma_color alto mezcla el amarillo-verde de la fruta con las hojas.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class FiltroBilateral(Preprocessor):
    """Suavizado bilateral sobre los tres canales BGR.

    Args:
        d: Diámetro de la vecindad. Rango a barrer: 5, 7, 9.
        sigma_color: Tolerancia de color. Rango a barrer: 25 a 100.
        sigma_space: Alcance espacial. Rango a barrer: 25 a 75.

    Implementación prevista: cv2.bilateralFilter(image, d, sigma_color, sigma_space).
    """

    def __init__(self, d: int = 7, sigma_color: float = 50.0, sigma_space: float = 50.0, **kwargs) -> None:
        super().__init__(d=d, sigma_color=sigma_color, sigma_space=sigma_space, **kwargs)
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def apply(self, image: Image) -> Image:
        # TODO: PENDIENTE DE IMPLEMENTAR.
        raise NotImplementedError
