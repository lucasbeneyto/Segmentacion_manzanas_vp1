"""BLOQUE 2 — Segmentación.

Convierte una imagen (ya preprocesada) en una máscara binaria donde True marca
los píxeles de manzana. Solo se emplean técnicas clásicas de visión por
computador, las estudiadas en la asignatura.

Clase padre del bloque: `Segmenter`.
Refinamiento opcional posterior: `MaskRefiner` (morfología, filtrado por
forma, ...), que forma parte de este bloque porque opera sobre máscaras, no
sobre imágenes.

Segmentadores disponibles:
    threshold      : UmbralFijo, Otsu (canal a* de Lab)
    threshold_hsv  : UmbralHSV
    kmeans         : KMeansLab
    region_growing : CrecimientoRegiones
    watershed      : WatershedHSV
    mean_shift     : MeanShiftLab

Los segmentadores nuevos van en módulos de esta carpeta y se usan
importándolos desde `main.py`. `EJEMPLO_segmentador.py` es la plantilla a
copiar; no forma parte del sistema final.
"""

from apple_seg.segmentation.base import MaskRefiner, Segmenter

__all__ = ["Segmenter", "MaskRefiner"]
