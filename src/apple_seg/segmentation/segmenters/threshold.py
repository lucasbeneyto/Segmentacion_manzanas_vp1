"""Segmentación por umbral global y por Otsu en un canal cromático de Lab.

Por defecto trabajan sobre a* (verde -> rojo). Con `canal="b"` usan b*
(azul -> amarillo), que separa mucho mejor las manzanas amarillo-verdosas de
este dataset: en la exploración, un umbral fijo sobre b* da el mismo IoU que la
mejor caja HSV, mientras que sobre a* apenas separa nada
(notebooks/01_exploracion.ipynb, sección 2).
"""

from __future__ import annotations

import cv2

from apple_seg.core.types import GrayImage, Image, Mask
from apple_seg.segmentation.base import Segmenter


_CANALES = {"a": 1, "b": 2}


def _lab_channel(image: Image, canal: str = "a") -> GrayImage:
    """Extrae a* o b* codificado por OpenCV en uint8, con 128 como valor neutro."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, _CANALES[canal]]


def _lab_a_channel(image: Image) -> GrayImage:
    """Extrae a* codificado por OpenCV en uint8, con 128 como valor neutro."""
    return _lab_channel(image, "a")


def _comprobar_canal(canal: str) -> None:
    if canal not in _CANALES:
        raise ValueError(f"El canal debe ser 'a' o 'b', no {canal!r}.")


class UmbralFijo(Segmenter):
    """Selecciona canal > umbral, o canal <= umbral si invertir es True.

    El umbral usa la escala de OpenCV (0 a 255) y se calibra en desarrollo.
    `canal` es "a" (a*, por defecto) o "b" (b*).
    """

    def __init__(
        self, umbral: int = 128, invertir: bool = False, canal: str = "a", **kwargs
    ) -> None:
        if type(umbral) is not int or not 0 <= umbral <= 255:
            raise ValueError("El umbral debe ser un entero entre 0 y 255.")
        _comprobar_canal(canal)
        super().__init__(umbral=umbral, invertir=invertir, canal=canal, **kwargs)
        self.umbral = umbral
        self.invertir = invertir
        self.canal = canal

    def segment(self, image: Image) -> Mask:
        canal = _lab_channel(image, self.canal)
        if self.invertir:
            return canal <= self.umbral
        return canal > self.umbral


class Otsu(Segmenter):
    """Calcula el umbral sobre a* (o b*, con `canal="b"`) en cada imagen.

    Con invertir=True selecciona la clase con valores menores o iguales
    al umbral. La polaridad se elige en desarrollo.
    """

    def __init__(self, invertir: bool = False, canal: str = "a", **kwargs) -> None:
        _comprobar_canal(canal)
        super().__init__(invertir=invertir, canal=canal, **kwargs)
        self.invertir = invertir
        self.canal = canal

    def segment(self, image: Image) -> Mask:
        canal = _lab_channel(image, self.canal)
        modo = cv2.THRESH_BINARY_INV if self.invertir else cv2.THRESH_BINARY
        # El 0 no fija el umbral: con THRESH_OTSU sale del histograma de la imagen
        _, mascara = cv2.threshold(canal, 0, 255, modo | cv2.THRESH_OTSU)
        return mascara.astype(bool)
