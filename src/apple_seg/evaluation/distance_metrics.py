import cv2
import numpy as np

from apple_seg.core.types import Mask
from apple_seg.evaluation.base import Metric


class Hausdorff(Metric):
    """Mide la distancia entre contornos en proporción a la diagonal de la imagen.

    Devuelve `NaN` si alguna máscara está vacía y no hay contorno que comparar.
    """
    name = "hausdorff"
    higher_is_better = False

    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        # Excluimos las máscaras vacías porque no tienen contorno
        if not mascara_predicha.any() or not mascara_original.any():
            return float("nan")

        # Extraemos los contornos de ambas máscaras
        contornos_predichos, _ = cv2.findContours(
            mascara_predicha.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        contornos_originales, _ = cv2.findContours(
            mascara_original.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )

        borde_predicho = np.zeros(mascara_predicha.shape, dtype=np.uint8)
        borde_original = np.zeros(mascara_original.shape, dtype=np.uint8)

        cv2.drawContours(borde_predicho, contornos_predichos, -1, 1, 1)
        cv2.drawContours(borde_original, contornos_originales, -1, 1, 1)

        # Invertimos los bordes para que los contornos valgan 0:
        # la transformada mide la distancia al cero más cercano
        distancias_predichas = cv2.distanceTransform(
            1 - borde_predicho, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        distancias_originales = cv2.distanceTransform(
            1 - borde_original, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

        # Cada transformada se consulta en los puntos del contorno contrario
        # para obtener la mayor distancia en cada direccion
        distancia_predicha = distancias_originales[borde_predicho == 1].max()
        distancia_original = distancias_predichas[borde_original == 1].max()

        # Usamos la diagonal para expresar la distancia en relación con el tamaño de la imagen
        alto, ancho = mascara_original.shape
        diagonal = np.hypot(alto - 1, ancho - 1)

        # Evitamos dividir entre cero en imágenes de un solo píxel
        if diagonal == 0:
            return 0.0

        # Hausdorff normalizada = max(h(A,B), h(B,A)) / diagonal
        return float(max(distancia_predicha, distancia_original) / diagonal)
