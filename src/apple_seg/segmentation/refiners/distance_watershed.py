"""Separación de manzanas en contacto: transformada de distancia + Watershed.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Dentro de cada bloque de varias manzanas fusionadas, los máximos de la
transformada de distancia marcan sus centros; Watershed traza la frontera
entre ellas. En IoU binario apenas cambia nada (las fronteras son de 1 px):
lo que mejora son las métricas por objetos y count_error.
Nota: el segmentador WatershedHSV ya hace algo parecido internamente.
Riesgo: con bordes irregulares puede partir una misma manzana en dos.
"""

from __future__ import annotations

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class SeparacionWatershed(MaskRefiner):
    """Separa regiones fusionadas con marcadores de la transformada de distancia.

    Args:
        fraccion_distancia: Fracción del máximo de distancia para fijar los marcadores.
            Rango a barrer: 0.4, 0.5, 0.6, 0.7.

    Implementación prevista: cv2.distanceTransform(mask, cv2.DIST_L2, 5), umbral relativo para
        las semillas, cv2.connectedComponents para etiquetarlas y cv2.watershed;
        las líneas divisorias (-1) pasan a False.
    """

    def __init__(self, fraccion_distancia: float = 0.5, **kwargs) -> None:
        super().__init__(fraccion_distancia=fraccion_distancia, **kwargs)
        self.fraccion_distancia = fraccion_distancia

    def apply(self, mask: Mask) -> Mask:
        # TODO: PENDIENTE DE IMPLEMENTAR. Debe devolver bool con la misma forma.
        raise NotImplementedError
