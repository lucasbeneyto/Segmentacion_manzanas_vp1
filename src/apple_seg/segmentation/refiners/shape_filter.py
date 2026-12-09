"""Filtrado de componentes conectados por forma."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class FiltroForma(MaskRefiner):
    """Conserva las regiones con la circularidad y la proporción ancho/alto indicadas."""

    def __init__(
        self,
        circularidad_minima: float = 0.35,
        aspecto_minimo: float = 0.5,
        aspecto_maximo: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(
            circularidad_minima=circularidad_minima,
            aspecto_minimo=aspecto_minimo,
            aspecto_maximo=aspecto_maximo,
            **kwargs,
        )
        self.circularidad_minima = circularidad_minima
        self.aspecto_minimo = aspecto_minimo
        self.aspecto_maximo = aspecto_maximo

    def apply(self, mask: Mask) -> Mask:
        # Componentes con la misma conectividad que el evaluador
        numero, etiquetas, datos, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        regiones_validas = np.zeros(numero, dtype=bool)

        for etiqueta in range(1, numero):
            x, y, ancho, alto, area = datos[etiqueta]
            # Relación de aspecto = ancho / alto
            aspecto = ancho / alto
            if not self.aspecto_minimo <= aspecto <= self.aspecto_maximo:
                continue

            # Perimetro exterior más los contornos de los agujeros de la región
            region = (etiquetas[y:y + alto, x:x + ancho] == etiqueta).astype(np.uint8)
            contornos, _ = cv2.findContours(region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            perimetro = sum(cv2.arcLength(contorno, True) for contorno in contornos)
            if perimetro == 0:
                continue

            # Circularidad = 4 * pi * área / perimetro²
            circularidad = 4 * np.pi * area / perimetro**2
            regiones_validas[etiqueta] = circularidad >= self.circularidad_minima

        # Máscara a partir de las etiquetas válidas, sin rellenar los agujeros
        return regiones_validas[etiquetas]
