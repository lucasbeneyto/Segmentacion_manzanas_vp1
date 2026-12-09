"""K-means en Lab con selección de grupos apoyada en una máscara HSV."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from apple_seg.core.types import Image, Mask
from apple_seg.segmentation.base import Segmenter
from apple_seg.segmentation.segmenters.threshold_hsv import UmbralHSV


class KMeansLab(Segmenter):
    """Agrupa píxeles por color y conserva grupos con suficiente apoyo HSV.

    Ajusta los centros a una muestra de cada imagen y después asigna todos
    los píxeles al centro más cercano. El apoyo de un grupo es la fracción
    de sus píxeles que marca el umbral HSV.
    """

    def __init__(
        self,
        rangos: Sequence[Sequence[Sequence[int]]],
        k: int = 5,
        apoyo_minimo: float = 0.10,
        max_muestras: int = 10_000,
        semilla: int = 42,
        **kwargs,
    ) -> None:
        if type(k) is not int or k < 2:
            raise ValueError("k debe ser un entero mayor o igual que 2.")
        if not 0 < apoyo_minimo <= 1:
            raise ValueError("El apoyo mínimo debe estar entre 0 (excluido) y 1.")
        if type(max_muestras) is not int or max_muestras < k:
            raise ValueError("max_muestras debe ser un entero mayor o igual que k.")
        if type(semilla) is not int or not 0 <= semilla <= 2**31 - 1:
            raise ValueError("La semilla debe ser un entero entre 0 y 2**31 - 1.")

        self.umbral_hsv = UmbralHSV(rangos)
        self.k = k
        self.apoyo_minimo = apoyo_minimo
        self.max_muestras = max_muestras
        self.semilla = semilla
        super().__init__(
            rangos=self.umbral_hsv.rangos,
            k=k,
            apoyo_minimo=apoyo_minimo,
            max_muestras=max_muestras,
            semilla=semilla,
            **kwargs,
        )

    def grupos_y_apoyo(self, image: Image) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve el grupo de cada píxel y la parte de cada grupo que marca HSV."""
        colores = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        # Muestra para ajustar los centros, sin limitar los píxeles que se etiquetan
        muestras = colores
        if len(colores) > self.max_muestras:
            rng = np.random.default_rng(self.semilla)
            indices = rng.choice(len(colores), size=self.max_muestras, replace=False)
            muestras = colores[indices]

        k = min(self.k, len(muestras))
        if k == 1:
            grupos = np.zeros(len(colores), dtype=np.int32)
        else:
            # Semilla de OpenCV para los centros iniciales, aparte de la del muestreo
            cv2.setRNGSeed(self.semilla)
            criterio = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.2)
            _, _, centros = cv2.kmeans(
                muestras, k, None, criterio, 1, cv2.KMEANS_PP_CENTERS
            )
            # Centro más cercano de cada píxel, también para los que quedaron fuera de la muestra
            _, indices = cv2.batchDistance(
                colores, centros, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1
            )
            grupos = indices.ravel()

        candidatos = self.umbral_hsv.segment(image).ravel()
        total = np.bincount(grupos, minlength=k)
        marcados = np.bincount(grupos[candidatos], minlength=k)
        # Apoyo HSV = píxeles marcados / píxeles del grupo
        apoyo = np.divide(marcados, total, out=np.zeros(k), where=total > 0)
        return grupos.reshape(image.shape[:2]), apoyo

    def segment(self, image: Image) -> Mask:
        grupos, apoyo = self.grupos_y_apoyo(image)
        return (apoyo >= self.apoyo_minimo)[grupos]
