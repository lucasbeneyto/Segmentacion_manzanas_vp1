"""Filtrado de componentes conexas por forma.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Descarta regiones alargadas o poco compactas (ramas, tallos, hierba,
franjas de cielo o de hojas) que superan el filtro de área pero no tienen
forma de manzana. Circularidad C = 4·pi·área / perímetro² (1 = círculo).
Riesgo: las manzanas tapadas por hojas tienen contornos irregulares y baja
circularidad; los umbrales deben ser laxos.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class FiltroForma(MaskRefiner):
    """Elimina las componentes con circularidad o relación de aspecto fuera de rango.

    Args:
        circularidad_minima: Circularidad mínima. Rango a barrer: 0.35, 0.5, 0.65.
        aspecto_minimo: Mínimo de ancho/alto del bounding box.
        aspecto_maximo: Máximo de ancho/alto del bounding box.

    Implementación prevista: cv2.findContours, cv2.contourArea y cv2.arcLength para la
        circularidad, cv2.boundingRect para el aspecto, y volver a dibujar solo
        los contornos que pasan con cv2.drawContours (rellenos).
    """

    def __init__(self, circularidad_minima: float = 0.35, aspecto_minimo: float = 0.5, aspecto_maximo: float = 2.0, **kwargs) -> None:
        super().__init__(circularidad_minima=circularidad_minima, aspecto_minimo=aspecto_minimo, aspecto_maximo=aspecto_maximo, **kwargs)
        self.circularidad_minima = circularidad_minima
        self.aspecto_minimo = aspecto_minimo
        self.aspecto_maximo = aspecto_maximo

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
