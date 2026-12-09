"""
Apertura morfológica sobre la luminancia.

Erosión seguida de dilatación sobre V (HSV) o L* (Lab): elimina picos
brillantes pequeños, como los reflejos especulares. Un reflejo casi blanco
tiene saturación baja, así que el umbral HSV (S >= 130) lo sigue descartando:
esos agujeros los tapa mejor un refinador de máscara. No confundir con la
morfología sobre la máscara binaria, que va en segmentation/refiners/.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor

import cv2

class AperturaLuminancia(Preprocessor):
    """Apertura morfológica en escala de grises sobre V o L*, volviendo a BGR.

    Args:
        ksize: Lado del elemento estructurante, impar. Rango a barrer: 3, 5.
        forma: "elipse" o "rect".
        espacio: "hsv" (canal V) o "lab" (canal L*).
    """

    def __init__(self, ksize: int = 5, forma: str = "elipse", espacio: str = "hsv", **kwargs) -> None:
        super().__init__(ksize=ksize, forma=forma, espacio=espacio, **kwargs)
        self.ksize = ksize
        self.forma = forma
        self.espacio = espacio

    def apply(self, image: Image) -> Image:
        forma = cv2.MORPH_ELLIPSE if self.forma == "elipse" else cv2.MORPH_RECT
        elemento = cv2.getStructuringElement(forma, (self.ksize, self.ksize))
        # Apertura solo en luminancia para atenuar detalles brillantes pequeños
        if self.espacio == "hsv":
            h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
            v = cv2.morphologyEx(v, cv2.MORPH_OPEN, elemento)
            return cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)
        l, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
        l = cv2.morphologyEx(l, cv2.MORPH_OPEN, elemento)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR) 
