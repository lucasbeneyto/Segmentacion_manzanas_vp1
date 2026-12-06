"""Separación de regiones unidas mediante distancia y Watershed."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class SeparacionWatershed(MaskRefiner):
    """Separa regiones fusionadas usando semillas calculadas por componente."""

    def __init__(self, fraccion_distancia: float = 0.5, **kwargs) -> None:
        super().__init__(fraccion_distancia=fraccion_distancia, **kwargs)
        self.fraccion_distancia = fraccion_distancia

    def apply(self, mask: Mask) -> Mask:
        # Trabajamos por componentes para que cada una tenga su propio umbral.
        numero, etiquetas, datos, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        resultado = mask.copy()
        vecindad = np.ones((3, 3), dtype=np.uint8)

        for etiqueta in range(1, numero):
            x, y, ancho, alto, _ = datos[etiqueta]
            region = (etiquetas[y:y + alto, x:x + ancho] == etiqueta).astype(np.uint8)
            region = np.pad(region, 1)

            # Las semillas son las zonas más alejadas del fondo de esta región.
            distancia = cv2.distanceTransform(region, cv2.DIST_L2, 5)
            semillas = (distancia > self.fraccion_distancia * distancia.max()).astype(np.uint8)
            numero_semillas, marcadores = cv2.connectedComponents(semillas, connectivity=8)
            if numero_semillas <= 2:
                continue

            # Marcamos el fondo con 1, las semillas desde 2 y el resto como desconocido.
            marcadores += 1
            marcadores[(region != 0) & (semillas == 0)] = 0
            relieve = cv2.normalize(distancia, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            relieve = cv2.cvtColor(255 - relieve, cv2.COLOR_GRAY2BGR)
            cv2.watershed(relieve, marcadores)

            # Quitamos las fronteras y los contactos diagonales entre etiquetas distintas.
            separada = (region != 0) & (marcadores > 1)
            for marca in range(2, numero_semillas + 1):
                otras = ((marcadores > 1) & (marcadores < marca)).astype(np.uint8)
                cercanas = cv2.dilate(otras, vecindad).astype(bool)
                separada[(marcadores == marca) & cercanas] = False

            recorte = resultado[y:y + alto, x:x + ancho]
            recorte[region[1:-1, 1:-1] != 0] = separada[1:-1, 1:-1][
                region[1:-1, 1:-1] != 0
            ]

        return resultado
