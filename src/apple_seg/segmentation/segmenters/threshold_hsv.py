"""Segmentación por rangos de color en HSV."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter


class UmbralHSV(Segmenter):
    """Marca los píxeles que pertenecen a cualquiera de los rangos HSV.

    Cada rango contiene un límite inferior y otro superior inclusivos, ambos
    en orden H, S, V. En OpenCV H va de 0 a 179 y S, V de 0 a 255.
    Para un color que cruza el extremo del tono, se configuran dos rangos.
    """

    def __init__(self, rangos: Sequence[Sequence[Sequence[int]]], **kwargs) -> None:
        # Comprobacion de los límites según la escala HSV de OpenCV
        limites = []
        for inferior, superior in rangos:
            if len(inferior) != 3 or len(superior) != 3:
                raise ValueError("Cada límite debe contener H, S y V.")
            for minimo, maximo, tope in zip(inferior, superior, (179, 255, 255)):
                if type(minimo) is not int or type(maximo) is not int:
                    raise ValueError("Los límites HSV deben ser enteros.")
                if not 0 <= minimo <= maximo <= tope:
                    raise ValueError("Los límites HSV deben estar ordenados y dentro de escala.")
            limites.append((tuple(inferior), tuple(superior)))
        if not limites:
            raise ValueError("Configura al menos un rango HSV.")
        self.rangos = tuple(limites)
        super().__init__(rangos=self.rangos, **kwargs)

    def segment(self, image: Image) -> Mask:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Unión de los intervalos, incluido el del otro extremo del tono si se configuro
        mascara = np.zeros(image.shape[:2], dtype=np.uint8)
        for inferior, superior in self.rangos:
            mascara |= cv2.inRange(hsv, inferior, superior)
        return mascara.astype(bool)
