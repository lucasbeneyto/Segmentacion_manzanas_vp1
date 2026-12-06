"""Refinadores de máscara: máscara bool (H, W) -> máscara bool (H, W).

Todos heredan de `segmentation.base.MaskRefiner` y se pasan al segmentador con
`refiner=...`: `Segmenter.predict` los aplica después de `segment`. Van aparte
del segmentador para poder medir en las tablas cuánto aporta el refinado.

Uno por fichero e independientes entre sí; las combinaciones se prueban en los
experimentos de `main.py`.

    opening              AperturaMascara      PENDIENTE DE IMPLEMENTAR
    closing              CierreMascara        PENDIENTE DE IMPLEMENTAR
    area_filter          FiltroArea           PENDIENTE DE IMPLEMENTAR
    shape_filter         FiltroForma          PENDIENTE DE IMPLEMENTAR
    distance_watershed   SeparacionWatershed  PENDIENTE DE IMPLEMENTAR
    hough_circles        ReconstruccionHough  PENDIENTE DE IMPLEMENTAR

`EJEMPLO_refinador.py` es la plantilla a copiar; no forma parte del sistema.
"""

from apple_seg.segmentation.refiners.area_filter import FiltroArea
from apple_seg.segmentation.refiners.closing import CierreMascara
from apple_seg.segmentation.refiners.distance_watershed import SeparacionWatershed
from apple_seg.segmentation.refiners.hough_circles import ReconstruccionHough
from apple_seg.segmentation.refiners.opening import AperturaMascara
from apple_seg.segmentation.refiners.shape_filter import FiltroForma

__all__ = [
    "AperturaMascara",
    "CierreMascara",
    "FiltroArea",
    "FiltroForma",
    "SeparacionWatershed",
    "ReconstruccionHough",
]
