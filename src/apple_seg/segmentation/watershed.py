"""Watershed con marcadores obtenidos de una máscara HSV."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.registry import SEGMENTERS
from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter
from apple_seg.segmentation.threshold_hsv import UmbralHSV


@SEGMENTERS.register("watershed_hsv")
class WatershedHSV(Segmenter):
    """Separa las regiones candidatas mediante marcadores internos.

    El marcador de cada núcleo sale de los píxeles suficientemente alejados
    del fondo, según la distancia máxima de su componente HSV. La máscara
    final contiene los píxeles candidatos asignados a un marcador de fruto.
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
        # tocan el límite de la imagen, donde OpenCV dibuja una divisoria.
        mascara = np.pad(candidata, 1)
        binaria = mascara.astype(np.uint8)
        distancia = cv2.distanceTransform(binaria, cv2.DIST_L2, cv2.DIST_MASK_5)
        total, componentes = cv2.connectedComponents(binaria, connectivity=8)
        maximos = np.zeros(total, dtype=np.float32)
        np.maximum.at(maximos, componentes[mascara], distancia[mascara])
        nucleos = mascara & (distancia >= self.fraccion_distancia * maximos[componentes])
        _, etiquetas_nucleos = cv2.connectedComponents(nucleos.astype(np.uint8), connectivity=8)

        marcadores = np.zeros(mascara.shape, dtype=np.int32)
        marcadores[~mascara] = 1  # Fondo conocido.
        marcadores[nucleos] = etiquetas_nucleos[nucleos] + 1
        imagen_con_borde = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        etiquetas = cv2.watershed(imagen_con_borde, marcadores)[1:-1, 1:-1]
        return np.where(candidata & (etiquetas > 1), etiquetas - 1, 0).astype(np.int32)

    def segment(self, image: Image) -> Mask:
        return self.segment_instances(image) > 0
