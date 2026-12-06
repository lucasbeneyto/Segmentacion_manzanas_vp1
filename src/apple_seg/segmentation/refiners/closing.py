"""Cierre morfológico de la máscara (dilatación + erosión).

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Tapa agujeros pequeños dentro de las manzanas (los brillos especulares) y
une las dos mitades de una manzana partida por una hoja estrecha.
Riesgo: fusiona manzanas próximas y puede rellenar huecos de fondo entre
hojas, bajando la precisión.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class CierreMascara(MaskRefiner):
    """Cierre morfológico sobre la máscara binaria.

    Args:
        ksize: Lado del elemento estructurante, impar. Rango a barrer: 5, 7, 9, 11.
        forma: "elipse" o "rect".
        iteraciones: Repeticiones. Rango a barrer: 1, 2.

    Implementación prevista: cv2.getStructuringElement y cv2.morphologyEx(mask.astype(np.uint8),
        cv2.MORPH_CLOSE, elemento, iterations=iteraciones), de vuelta a bool.
    """

    def __init__(self, ksize: int = 7, forma: str = "elipse", iteraciones: int = 1, **kwargs) -> None:
        super().__init__(ksize=ksize, forma=forma, iteraciones=iteraciones, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.iteraciones = iteraciones

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
