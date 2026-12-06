"""EJEMPLO — plantilla de un refinador de máscara. NO forma parte del sistema final.

Este fichero existe solo para enseñar cómo se implementa un `MaskRefiner`. La
técnica que aplica (una apertura morfológica) es deliberadamente simple: no es
una propuesta de método para el proyecto.

Para crear un refinador real:
    1. Copia este fichero en esta carpeta con un nombre descriptivo
       (p. ej. `morphology.py`).
    2. Cambia el nombre de la clase.
    3. Implementa `apply`: recibe una máscara bool (H, W) y devuelve otra
       máscara bool con la misma forma.
    4. En `main.py`, pásalo a un segmentador con `refiner=...`, y pon el
       mismo segmentador sin refinador al lado para medir cuánto aporta.
"""

from __future__ import annotations

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class EjemploRefinador(MaskRefiner):
    """EJEMPLO: apertura morfológica sobre la máscara. NO es una propuesta de método.

    Plantilla de `MaskRefiner`: bool (H, W) -> bool (H, W). Los refinadores se
    declaran aparte del segmentador para poder medir en las tablas cuánto
    aportan, en lugar de esconderlos dentro de `segment`.

    Args:
        ksize: Lado del elemento estructurante elíptico.
    """

    def __init__(self, ksize: int = 5, **kwargs) -> None:
        super().__init__(ksize=ksize, **kwargs)
        self.ksize = ksize

    def apply(self, mask: Mask) -> Mask:
        elemento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.ksize, self.ksize))
        abierta = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, elemento)
        return abierta.astype(bool)
