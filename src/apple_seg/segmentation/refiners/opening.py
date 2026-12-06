"""Apertura morfológica de la máscara (erosión + dilatación).

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Elimina las motas sueltas (ruido de follaje y hierba) y rompe puentes
finos entre regiones, sin encoger las manzanas grandes. Es el refinador más
directo contra las ~530 componentes de más por imagen.
Riesgo: con un elemento grande (>= 9x9) borra manzanas pequeñas lejanas y
fragmentos de manzanas muy ocluidas.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class AperturaMascara(MaskRefiner):
    """Apertura morfológica sobre la máscara binaria.

    Args:
        ksize: Lado del elemento estructurante, impar. Rango a barrer: 3, 5, 7.
        forma: "elipse" (recomendada, por la forma de la fruta) o "rect".
        iteraciones: Repeticiones. Rango a barrer: 1, 2.

    Implementación prevista: cv2.getStructuringElement y cv2.morphologyEx(mask.astype(np.uint8),
        cv2.MORPH_OPEN, elemento, iterations=iteraciones), de vuelta a bool.
    """

    def __init__(self, ksize: int = 5, forma: str = "elipse", iteraciones: int = 1, **kwargs) -> None:
        super().__init__(ksize=ksize, forma=forma, iteraciones=iteraciones, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.iteraciones = iteraciones

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
