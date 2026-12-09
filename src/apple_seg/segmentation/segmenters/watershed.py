"""Watershed con marcadores obtenidos de una máscara HSV."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter
from apple_seg.segmentation.segmenters.threshold_hsv import UmbralHSV


class WatershedHSV(Segmenter):
    """Usa Watershed para separar regiones de la máscara HSV.

    En cada región, los píxeles más alejados del fondo sirven de semillas.
    El corte depende de la distancia máxima de esa región. Al final solo
    quedan píxeles de la máscara HSV asignados a una semilla de fruto.
    """

    def __init__(
        self,
        rangos: Sequence[Sequence[Sequence[int]]],
        fraccion_distancia: float = 0.6,
        **kwargs,
    ) -> None:
        if not 0 < fraccion_distancia <= 1:
            raise ValueError("La fracción de distancia debe estar entre 0 (excluido) y 1.")
        self.umbral_hsv = UmbralHSV(rangos)
        self.fraccion_distancia = float(fraccion_distancia)
        super().__init__(
            rangos=self.umbral_hsv.rangos,
            fraccion_distancia=self.fraccion_distancia,
            **kwargs,
        )

    def segment_instances(self, image: Image) -> np.ndarray:
        """Devuelve etiquetas int32. Cero representa fondo o una divisoria."""
        candidata = self.umbral_hsv.segment(image)
        if not candidata.any():
            return np.zeros(candidata.shape, dtype=np.int32)

        # El borde añadido permite crear marcadores también para frutos que
        # tocan el límite de la imagen, donde OpenCV dibuja una divisoria
        mascara = np.pad(candidata, 1)
        binaria = mascara.astype(np.uint8)
        distancia = cv2.distanceTransform(binaria, cv2.DIST_L2, cv2.DIST_MASK_5)
        total, componentes = cv2.connectedComponents(binaria, connectivity=8)
        # Distancia máxima por componente: cada núcleo usa un corte relativo a su región
        # maximum.at acumula aunque muchos píxeles tengan la misma etiqueta
        maximos = np.zeros(total, dtype=np.float32)
        np.maximum.at(maximos, componentes[mascara], distancia[mascara])
        nucleos = mascara & (distancia >= self.fraccion_distancia * maximos[componentes])
        _, etiquetas_nucleos = cv2.connectedComponents(nucleos.astype(np.uint8), connectivity=8)

        # Marcadores: 0 sin asignar, 1 fondo conocido, desde 2 los núcleos de fruto
        marcadores = np.zeros(mascara.shape, dtype=np.int32)
        marcadores[~mascara] = 1
        marcadores[nucleos] = etiquetas_nucleos[nucleos] + 1
        imagen_con_borde = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        etiquetas = cv2.watershed(imagen_con_borde, marcadores)[1:-1, 1:-1]
        # Solo etiquetas de fruto dentro de la máscara HSV, sin fondo ni divisorias
        return np.where(candidata & (etiquetas > 1), etiquetas - 1, 0).astype(np.int32)

    def segment(self, image: Image) -> Mask:
        return self.segment_instances(image) > 0
