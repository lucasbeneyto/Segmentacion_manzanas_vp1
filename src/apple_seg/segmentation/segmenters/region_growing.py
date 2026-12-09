"""Crecimiento de regiones por similitud local en Lab."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter
from apple_seg.segmentation.segmenters.threshold_hsv import UmbralHSV


def _distancias_vecinos(lab: Image) -> tuple[np.ndarray, np.ndarray]:
    """Distancia euclídea al cuadrado entre vecinos horizontales y verticales."""
    # Enteros con margen para restar colores y elevar las diferencias al cuadrado
    colores = lab.astype(np.int32)
    horizontal = colores[:, 1:] - colores[:, :-1]
    vertical = colores[1:] - colores[:-1]
    return (
        np.einsum("ijk,ijk->ij", horizontal, horizontal),
        np.einsum("ijk,ijk->ij", vertical, vertical),
    )


def _componentes_vecinos(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    tolerancia: float,
) -> tuple[int, np.ndarray]:
    """Agrupa píxeles unidos por vecinos horizontales o verticales de color parecido."""
    alto, ancho = horizontal.shape[0], vertical.shape[1]
    malla = np.zeros((2 * alto - 1, 2 * ancho - 1), dtype=np.uint8)
    # Las filas y columnas pares representan los píxeles. Entre dos vecinos
    # se abre un enlace si su distancia en Lab no supera la tolerancia
    malla[::2, ::2] = 1
    limite = tolerancia * tolerancia
    malla[::2, 1::2] = horizontal <= limite
    malla[1::2, ::2] = vertical <= limite

    # Se etiqueta la malla con conectividad 4 para no saltarse los enlaces en diagonal
    total, etiquetas = cv2.connectedComponents(malla, connectivity=4)
    return total, etiquetas[::2, ::2]


def _alcanzables(
    semillas: Mask,
    horizontal: np.ndarray,
    vertical: np.ndarray,
    tolerancia: float,
) -> Mask:
    """Marca los píxeles unidos a alguna semilla por vecinos similares."""
    total, grupos = _componentes_vecinos(horizontal, vertical, tolerancia)
    # Las semillas eligen grupos completos; una consulta por etiqueta devuelve la máscara
    alcanzados = np.zeros(total, dtype=bool)
    alcanzados[grupos[semillas]] = True
    return alcanzados[grupos]


class CrecimientoRegiones(Segmenter):
    """Propaga las semillas HSV hacia vecinos similares en el Lab de OpenCV.

    La tolerancia limita la distancia entre dos vecinos directos. Una cadena
    de diferencias pequeñas puede alcanzar un color distinto al de la semilla.
    """

    def __init__(
        self,
        rangos: Sequence[Sequence[Sequence[int]]],
        tolerancia: float = 4,
        **kwargs,
    ) -> None:
        if not np.isfinite(tolerancia) or tolerancia < 0:
            raise ValueError("La tolerancia debe ser finita y no negativa.")
        self.umbral_hsv = UmbralHSV(rangos)
        self.tolerancia = float(tolerancia)
        super().__init__(rangos=self.umbral_hsv.rangos, tolerancia=self.tolerancia, **kwargs)

    def segment(self, image: Image) -> Mask:
        semillas = self.umbral_hsv.segment(image)
        if not semillas.any():
            return semillas
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        horizontal, vertical = _distancias_vecinos(lab)
        return _alcanzables(semillas, horizontal, vertical, self.tolerancia)
