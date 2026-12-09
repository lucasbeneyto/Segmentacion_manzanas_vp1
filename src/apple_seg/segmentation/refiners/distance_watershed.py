"""Separación de regiones unidas mediante distancia y Watershed."""

import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.segmentation.base import MaskRefiner


class SeparacionWatershed(MaskRefiner):
    """Intenta separar regiones unidas a partir de sus puntos más alejados del fondo.

    `fraccion_distancia` fija el corte en relación con la distancia máxima de
    cada región. Si no salen al menos dos semillas, dejamos la región como está.
    """

    def __init__(self, fraccion_distancia: float = 0.5, **kwargs) -> None:
        super().__init__(fraccion_distancia=fraccion_distancia, **kwargs)
        self.fraccion_distancia = fraccion_distancia

    def apply(self, mask: Mask) -> Mask:
        # Umbral de distancia por componente, no para toda la máscara
        numero, etiquetas, datos, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        resultado = mask.copy()
        vecindad = np.ones((3, 3), dtype=np.uint8)

        for etiqueta in range(1, numero):
            x, y, ancho, alto, _ = datos[etiqueta]
            # Recorte de la región con un borde de fondo para medir la distancia
            region = (etiquetas[y:y + alto, x:x + ancho] == etiqueta).astype(np.uint8)
            region = np.pad(region, 1)

            # Las semillas son las zonas más alejadas del fondo de esta región
            distancia = cv2.distanceTransform(region, cv2.DIST_L2, 5)
            semillas = (distancia > self.fraccion_distancia * distancia.max()).astype(np.uint8)
            numero_semillas, marcadores = cv2.connectedComponents(semillas, connectivity=8)
            # El recuento incluye el fondo; con menos de dos semillas no hay nada que separar
            if numero_semillas <= 2:
                continue

            # Marcadores: fondo = 1, semillas desde 2 y zona sin asignar = 0
            marcadores += 1
            marcadores[(region != 0) & (semillas == 0)] = 0
            # Relieve invertido: las zonas más alejadas del fondo quedan más bajas
            relieve = cv2.normalize(distancia, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            relieve = cv2.cvtColor(255 - relieve, cv2.COLOR_GRAY2BGR)
            cv2.watershed(relieve, marcadores)

            # Sin divisorias ni contactos entre etiquetas distintas con conectividad 8
            separada = (region != 0) & (marcadores > 1)
            for marca in range(2, numero_semillas + 1):
                otras = ((marcadores > 1) & (marcadores < marca)).astype(np.uint8)
                cercanas = cv2.dilate(otras, vecindad).astype(bool)
                separada[(marcadores == marca) & cercanas] = False

            # Se actualizan solo los píxeles de esta región, sin el borde añadido
            recorte = resultado[y:y + alto, x:x + ancho]
            recorte[region[1:-1, 1:-1] != 0] = separada[1:-1, 1:-1][
                region[1:-1, 1:-1] != 0
            ]

        return resultado
