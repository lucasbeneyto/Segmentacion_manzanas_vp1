"""Filtrado de componentes conectados por área."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class FiltroArea(MaskRefiner):
    """Elimina las regiones con menos de `area_minima` píxeles."""

    def __init__(self, area_minima: int = 200, conectividad: int = 8, **kwargs) -> None:
        super().__init__(area_minima=area_minima, conectividad=conectividad, **kwargs)
        self.area_minima = area_minima
        self.conectividad = conectividad

    def apply(self, mask: Mask) -> Mask:
        # Componentes y áreas para el corte por tamaño
        _, etiquetas, datos, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=self.conectividad
        )
        regiones_validas = datos[:, cv2.CC_STAT_AREA] >= self.area_minima
        # El fondo tiene etiqueta 0 y se descarta aunque supere el área mínima
        regiones_validas[0] = False
        return regiones_validas[etiquetas]
