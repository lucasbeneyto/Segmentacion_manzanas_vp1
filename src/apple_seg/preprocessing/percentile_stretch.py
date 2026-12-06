"""Estiramiento de contraste por percentiles en canales de Lab.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

En cada imagen, el percentil p_min pasa a 0 y el p_max a 255, con
reparto lineal entre medias. Pensado para a* y b*, donde se separan hoja y
fruta. No cambia la partición de Otsu (es lineal) y perjudica a un umbral
fijo (cada imagen se estira distinto); puede influir en K-means y Mean Shift.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class EstiramientoPercentiles(Preprocessor):
    """Estiramiento lineal por percentiles de los canales indicados de Lab.

    Args:
        p_min: Percentil inferior. Rango a barrer: 1, 2, 5.
        p_max: Percentil superior. Rango a barrer: 95, 98, 99.
        canales: Canales de Lab a estirar, entre "L", "a" y "b".

    Implementación prevista: cv2.cvtColor a Lab, np.percentile por canal, reescalado lineal con np.clip
        y cv2.cvtColor de vuelta a BGR.
    """

    def __init__(self, p_min: float = 2.0, p_max: float = 98.0, canales: tuple[str, ...] = ("a", "b"), **kwargs) -> None:
        super().__init__(p_min=p_min, p_max=p_max, canales=canales, **kwargs)
        self.p_min = p_min
        self.p_max = p_max
        self.canales = canales

    def apply(self, image: Image) -> Image:
        # TODO: PENDIENTE DE IMPLEMENTAR.
        raise NotImplementedError
