"""Segmentación por Mean Shift con agrupación espacial de los colores modales."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter
from apple_seg.segmentation.segmenters.region_growing import _componentes_vecinos, _distancias_vecinos
from apple_seg.segmentation.segmenters.threshold_hsv import UmbralHSV


class MeanShiftLab(Segmenter):
    """Agrupa píxeles vecinos que convergen a colores Lab parecidos.

    Mean Shift da un color suavizado por píxel, no una etiqueta. Unimos
    vecinos con colores suavizados parecidos para formar las regiones.
    Después conservamos las regiones con suficiente apoyo de la máscara HSV
    de la imagen de entrada.
    """

    def __init__(
        self,
        rangos: Sequence[Sequence[Sequence[int]]],
        radio_espacial: float = 5,
        radio_color: float = 15,
        tolerancia_union: float = 6,
        apoyo_minimo: float = 0.10,
        **kwargs,
    ) -> None:
        if not np.isfinite(radio_espacial) or radio_espacial <= 0:
            raise ValueError("El radio espacial debe ser finito y positivo.")
        if not np.isfinite(radio_color) or radio_color <= 0:
            raise ValueError("El radio de color debe ser finito y positivo.")
        if not np.isfinite(tolerancia_union) or tolerancia_union < 0:
            raise ValueError("La tolerancia de unión debe ser finita y no negativa.")
        if not 0 < apoyo_minimo <= 1:
            raise ValueError("El apoyo mínimo debe estar entre 0 (excluido) y 1.")

        self.umbral_hsv = UmbralHSV(rangos)
        self.radio_espacial = float(radio_espacial)
        self.radio_color = float(radio_color)
        self.tolerancia_union = float(tolerancia_union)
        self.apoyo_minimo = float(apoyo_minimo)
        super().__init__(
            rangos=self.umbral_hsv.rangos,
            radio_espacial=self.radio_espacial,
            radio_color=self.radio_color,
            tolerancia_union=self.tolerancia_union,
            apoyo_minimo=self.apoyo_minimo,
            **kwargs,
        )

    def grupos_y_apoyo(self, image: Image) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve las etiquetas de región y la fracción HSV de cada región."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        criterio = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 5, 1)
        # El filtrado aproxima colores a sus modos; aún no da etiquetas de región
        modos = cv2.pyrMeanShiftFiltering(
            lab, self.radio_espacial, self.radio_color, maxLevel=1, termcrit=criterio
        )
        # Regiones por similitud entre vecinos del color filtrado
        horizontal, vertical = _distancias_vecinos(modos)
        total, etiquetas = _componentes_vecinos(horizontal, vertical, self.tolerancia_union)
        # Apoyo HSV por región sobre la imagen de entrada, antes de Mean Shift
        candidatos = self.umbral_hsv.segment(image)
        tamanos = np.bincount(etiquetas.ravel(), minlength=total)
        marcados = np.bincount(etiquetas[candidatos], minlength=total)
        apoyo = np.divide(marcados, tamanos, out=np.zeros(total), where=tamanos > 0)
        return etiquetas, apoyo

    def segment(self, image: Image) -> Mask:
        etiquetas, apoyo = self.grupos_y_apoyo(image)
        return (apoyo >= self.apoyo_minimo)[etiquetas]
