"""Segmentación por umbral global y por Otsu en el canal a* de Lab."""

from __future__ import annotations

import cv2

from apple_seg.core.registry import SEGMENTERS
from apple_seg.core.types import GrayImage, Image, Mask
from apple_seg.segmentation.base import Segmenter


def _lab_a_channel(image: Image) -> GrayImage:
    """Extrae a* codificado por OpenCV en uint8, con 128 como valor neutro."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1]


@SEGMENTERS.register("umbral_fijo")
class UmbralFijo(Segmenter):
    """Selecciona a* > umbral, o a* <= umbral si invertir es True.

    El umbral usa la escala de OpenCV (0 a 255) y se calibra en desarrollo.
    """

    def __init__(
        self, umbral: int = 128, invertir: bool = False, **kwargs
    ) -> None:
        if type(umbral) is not int or not 0 <= umbral <= 255:
            raise ValueError("El umbral debe ser un entero entre 0 y 255.")
        super().__init__(umbral=umbral, invertir=invertir, **kwargs)
        self.umbral = umbral
        self.invertir = invertir

    def segment(self, image: Image) -> Mask:
        canal = _lab_a_channel(image)
        if self.invertir:
            return canal <= self.umbral
        return canal > self.umbral


@SEGMENTERS.register("otsu")
class Otsu(Segmenter):
    """Calcula el umbral sobre a* en cada imagen.

    Con invertir=True selecciona la clase con valores menores o iguales
    al umbral. La polaridad se elige en desarrollo.
    """

    def __init__(self, invertir: bool = False, **kwargs) -> None:
        super().__init__(invertir=invertir, **kwargs)
        self.invertir = invertir

    def segment(self, image: Image) -> Mask:
        canal = _lab_a_channel(image)
        modo = cv2.THRESH_BINARY_INV if self.invertir else cv2.THRESH_BINARY
        _, mascara = cv2.threshold(canal, 0, 255, modo | cv2.THRESH_OTSU)
        return mascara.astype(bool)
