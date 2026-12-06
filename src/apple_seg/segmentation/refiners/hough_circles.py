"""Reconstrucción de manzanas con la transformada de Hough para círculos.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Busca circunferencias a partir de los arcos visibles en la máscara y
añade el círculo completo, para recuperar manzanas parcialmente tapadas.
Riesgo: caro y propenso a falsos positivos con los arcos del follaje; un
radio mal estimado degrada el IoU en los bordes. Es el menos prioritario.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class ReconstruccionHough(MaskRefiner):
    """Completa manzanas ocluidas con los círculos detectados por Hough.

    Args:
        dp: Resolución inversa del acumulador. Rango a barrer: 1, 1.2.
        distancia_minima: Distancia mínima entre centros, en píxeles. Rango: 15 a 30.
        param2: Umbral de votos. Rango a barrer: 15, 25, 35.
        radio_minimo: Radio mínimo en píxeles; ajustar al tamaño real de las manzanas.
        radio_maximo: Radio máximo en píxeles; ajustar al tamaño real de las manzanas.

    Implementación prevista: cv2.HoughCircles sobre la máscara en uint8 (o sus bordes) con
        cv2.HOUGH_GRADIENT, y cv2.circle relleno sobre la máscara por cada
        círculo detectado.
    """

    def __init__(self, dp: float = 1.2, distancia_minima: int = 20, param2: int = 25, radio_minimo: int = 10, radio_maximo: int = 80, **kwargs) -> None:
        super().__init__(dp=dp, distancia_minima=distancia_minima, param2=param2, radio_minimo=radio_minimo, radio_maximo=radio_maximo, **kwargs)
        self.dp = dp
        self.distancia_minima = distancia_minima
        self.param2 = param2
        self.radio_minimo = radio_minimo
        self.radio_maximo = radio_maximo

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
