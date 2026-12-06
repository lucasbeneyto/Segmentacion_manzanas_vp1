"""Filtrado de componentes conexas por área.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Etiqueta las componentes conexas y descarta las de área menor que la de
la manzana más pequeña plausible. Limpia las motas con un criterio exacto de
tamaño, sin deformar las regiones que se quedan.
Riesgo: un umbral alto quita manzanas lejanas o casi tapadas. El valor
razonable puede salir de los percentiles de área del ground truth de train.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class FiltroArea(MaskRefiner):
    """Elimina las componentes conexas con menos de `area_minima` píxeles.

    Args:
        area_minima: Área mínima en píxeles. Rango a barrer: 50, 100, 200, 400, 800.
        conectividad: Vecindad del etiquetado: 4 u 8.

    Implementación prevista: cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity)
        y conservar las etiquetas con stats[:, cv2.CC_STAT_AREA] >= area_minima
        (la etiqueta 0 es el fondo).
    """

    def __init__(self, area_minima: int = 200, conectividad: int = 8, **kwargs) -> None:
        super().__init__(area_minima=area_minima, conectividad=conectividad, **kwargs)
        self.area_minima = area_minima
        self.conectividad = conectividad

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
