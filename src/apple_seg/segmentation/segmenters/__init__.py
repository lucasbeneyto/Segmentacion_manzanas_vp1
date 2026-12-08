"""Segmentadores: imagen BGR uint8 (H, W, 3) -> máscara bool (H, W).

Todos heredan de `segmentation.base.Segmenter`.

    threshold      : UmbralFijo, Otsu (canal a* de Lab)
    threshold_chromatic : UmbralCromatico (canal cromático a medida: b*-alpha*ExG
                     o min(R,G)-B; umbral aprendido en fit). Idea de la sección 5b
                     del notebook de exploración.
    threshold_hsv  : UmbralHSV. También es la máscara candidata o de semillas
                     de K-means, crecimiento de regiones, Watershed y Mean Shift.
    kmeans         : KMeansLab
    region_growing : CrecimientoRegiones (sus funciones de vecindad las reutiliza
                     mean_shift)
    watershed      : WatershedHSV
    mean_shift     : MeanShiftLab

Lo que comparten solo los segmentadores entre sí vive aquí dentro; en
`segmentation/` queda únicamente lo común a segmentadores y refinadores.
"""

from apple_seg.segmentation.segmenters.kmeans import KMeansLab
from apple_seg.segmentation.segmenters.mean_shift import MeanShiftLab
from apple_seg.segmentation.segmenters.region_growing import CrecimientoRegiones
from apple_seg.segmentation.segmenters.threshold import Otsu, UmbralFijo
from apple_seg.segmentation.segmenters.threshold_chromatic import UmbralCromatico
from apple_seg.segmentation.segmenters.threshold_hsv import UmbralHSV
from apple_seg.segmentation.segmenters.watershed import WatershedHSV

__all__ = [
    "UmbralFijo",
    "Otsu",
    "UmbralCromatico",
    "UmbralHSV",
    "KMeansLab",
    "CrecimientoRegiones",
    "WatershedHSV",
    "MeanShiftLab",
]
