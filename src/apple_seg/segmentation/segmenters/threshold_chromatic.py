"""Umbral sobre un canal cromático a medida (exploración, sección 5b del notebook).

Dos señales de "amarillez" pensadas para las manzanas amarillo-naranja de este
dataset, que un umbral de b* capta pero mezclándolas con el verdor del dosel:

    "amarillez_verde": b* - alpha * ExG, con ExG = 2G - R - B (índice de verdor).
        Resta el verde de las hojas para poder bajar el umbral y recuperar
        manzanas en sombra sin inundarse de follaje (hipótesis H5).
    "amarillez_rgb":   min(R, G) - B. Amarillez "dura": exige R y G altos y B
        bajo, y descarta los rojos puros, donde solo R es alto (hipótesis H6a).

El umbral no se fija a mano: se APRENDE en `fit` como el corte (>=) que maximiza
el IoU global sobre las muestras de ajuste, el mismo criterio por histograma que
usa la exploración para calibrar el umbral de b*. Por eso `requires_fit = True`.
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from apple_seg.core.types import GrayImage, Image, Mask, Sample
from apple_seg.segmentation.base import Segmenter

MODOS = ("amarillez_verde", "amarillez_rgb")


class UmbralCromatico(Segmenter):
    """Umbraliza un canal cromático a medida; el umbral se aprende en `fit`.

    Args:
        modo: "amarillez_verde" (b* - alpha*ExG) o "amarillez_rgb" (min(R,G) - B).
        alpha: peso del verdor en "amarillez_verde"; se ignora en "amarillez_rgb".
    """

    requires_fit = True

    def __init__(self, modo: str = "amarillez_verde", alpha: float = 0.20, **kwargs) -> None:
        if modo not in MODOS:
            raise ValueError(f"modo debe ser uno de {MODOS}, no {modo!r}.")
        if alpha < 0:
            raise ValueError("alpha no puede ser negativo.")
        super().__init__(modo=modo, alpha=float(alpha), **kwargs)
        self.modo = modo
        self.alpha = float(alpha)
        self.umbral_: float = 0.0  # se fija en fit

    def senal(self, image: Image) -> GrayImage:
        """Canal cromático a medida (float32, mayor = más probable manzana)."""
        b, g, r = (image[:, :, i].astype(np.float32) for i in range(3))
        if self.modo == "amarillez_rgb":
            return np.minimum(r, g) - b
        bstar = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
        exceso_verde = np.clip(2 * g - r - b, 0, None)
        return bstar - self.alpha * exceso_verde

    def fit(self, samples: Iterable[Sample], nbins: int = 512) -> "UmbralCromatico":
        """Ajusta el umbral con las muestras recibidas y devuelve el segmentador.

        Separa los píxeles de manzana y fondo en dos histogramas de `nbins`
        intervalos. Prueba los cortes del histograma y elige el de mayor IoU
        global de píxeles. La máscara conserva los valores `>=` al umbral.
        """
        senales, mascaras = [], []
        for muestra in samples:
            if muestra.gt_mask is not None:
                senales.append(self.senal(muestra.image))
                mascaras.append(muestra.gt_mask)
        if senales:
            # Mismos límites de histograma para fruta y fondo en todas las muestras de ajuste
            lo = min(float(s.min()) for s in senales)
            hi = max(float(s.max()) for s in senales)
            hist_m = np.zeros(nbins)
            hist_f = np.zeros(nbins)
            for senal, gt in zip(senales, mascaras):
                indice = np.clip((senal - lo) / (hi - lo + 1e-9) * (nbins - 1), 0, nbins - 1).astype(int)
                hist_m += np.bincount(indice[gt], minlength=nbins)
                hist_f += np.bincount(indice[np.logical_not(gt)], minlength=nbins)
            # Se acumula desde el final para contar los píxeles con señal >= corte
            acum_m = np.flip(np.flip(hist_m).cumsum())
            acum_f = np.flip(np.flip(hist_f).cumsum())
            # IoU = TP / (TP + FP + FN), con TP + FN = total de píxeles de manzana
            iou = acum_m / (acum_f + hist_m.sum() + 1e-9)
            # El mejor bin se convierte de nuevo a unidades de la señal
            self.umbral_ = lo + int(np.argmax(iou)) / (nbins - 1) * (hi - lo)
        self.is_fitted = True
        return self

    def segment(self, image: Image) -> Mask:
        return self.senal(image) >= self.umbral_
