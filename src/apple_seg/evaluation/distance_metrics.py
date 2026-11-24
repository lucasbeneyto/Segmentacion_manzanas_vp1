import cv2
import numpy as np

from apple_seg.core.registry import METRICS
from apple_seg.core.types import Mask
from apple_seg.evaluation.base import Metric


@METRICS.register("hausdorff")
class Hausdorff(Metric):
    higher_is_better = False

    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        # Excluimos las máscaras vacías.
        if not mascara_predicha.any() or not mascara_original.any():
            return float("nan")

        # Extraemos los contornos de ambas máscaras.
        contornos_predichos, _ = cv2.findContours(
            mascara_predicha.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        contornos_originales, _ = cv2.findContours(
            mascara_original.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )

        # Creamos imágenes binarias para dibujar los contornos.
        borde_predicho = np.zeros(mascara_predicha.shape, dtype=np.uint8)
        borde_original = np.zeros(mascara_original.shape, dtype=np.uint8)

        cv2.drawContours(borde_predicho, contornos_predichos, -1, 1, 1)
        cv2.drawContours(borde_original, contornos_originales, -1, 1, 1)

        # Calculamos las distancias al punto más cercano de cada contorno.
        distancias_predichas = cv2.distanceTransform(
            1 - borde_predicho, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        distancias_originales = cv2.distanceTransform(
            1 - borde_original, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

        # Obtenemos la máxima distancia en ambas direcciones.
        distancia_predicha = distancias_originales[borde_predicho == 1].max()
        distancia_original = distancias_predichas[borde_original == 1].max()

        # Calculamos la diagonal de la imagen.
        alto, ancho = mascara_original.shape
        diagonal = np.hypot(alto - 1, ancho - 1)

        # Evitamos dividir entre cero en imágenes de un solo píxel.
        if diagonal == 0:
            return 0.0

        # Hausdorff normalizada = max(h(A,B), h(B,A)) / diagonal
        return float(max(distancia_predicha, distancia_original) / diagonal)
