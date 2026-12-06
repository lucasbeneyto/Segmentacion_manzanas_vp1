"""Apertura morfológica sobre la luminancia.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Erosión seguida de dilatación sobre V (HSV) o L* (Lab): elimina picos
brillantes pequeños, como los reflejos especulares. Un reflejo casi blanco
tiene saturación baja, así que el umbral HSV (S >= 130) lo sigue descartando:
esos agujeros los tapa mejor un refinador de máscara. No confundir con la
morfología sobre la máscara binaria, que va en segmentation/refiners/.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class AperturaLuminancia(Preprocessor):
    """Apertura morfológica en escala de grises sobre V o L*, volviendo a BGR.

    Args:
        ksize: Lado del elemento estructurante, impar. Rango a barrer: 3, 5.
        forma: "elipse" o "rect".
        espacio: "hsv" (canal V) o "lab" (canal L*).

    Implementación prevista: cv2.cvtColor a HSV o Lab, cv2.getStructuringElement, cv2.morphologyEx con
        cv2.MORPH_OPEN sobre la luminancia y cv2.cvtColor de vuelta a BGR.
    """

    def __init__(self, ksize: int = 5, forma: str = "elipse", espacio: str = "hsv", **kwargs) -> None:
        super().__init__(ksize=ksize, forma=forma, espacio=espacio, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.espacio = espacio

    def apply(self, image: Image) -> Image:
        # TODO: PENDIENTE DE IMPLEMENTAR.
        raise NotImplementedError
