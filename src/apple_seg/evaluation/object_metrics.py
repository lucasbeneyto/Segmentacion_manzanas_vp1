import cv2
import numpy as np

from apple_seg.core.registry import METRICS
from apple_seg.core.types import Mask
from apple_seg.evaluation.base import Metric, confusion_objetos


@METRICS.register("object_precision")
class ObjectPrecision(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        verdaderos_positivos, falsos_positivos, _, _ = confusion_objetos(
            mascara_predicha, mascara_original
        )

        total = verdaderos_positivos + falsos_positivos

        # No existen detecciones.
        if total == 0:
            return float(not mascara_original.any())

        # Precision = TP / (TP + FP)
        return verdaderos_positivos / total


@METRICS.register("object_recall")
class ObjectRecall(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        verdaderos_positivos, _, falsos_negativos, _ = confusion_objetos(
            mascara_predicha, mascara_original
        )

        total = verdaderos_positivos + falsos_negativos

        # No existen regiones originales.
        if total == 0:
            return float(not mascara_predicha.any())

        # Recall = TP / (TP + FN)
        return verdaderos_positivos / total


@METRICS.register("object_f1")
class ObjectF1(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        (verdaderos_positivos, falsos_positivos, falsos_negativos, _) = (
            confusion_objetos(mascara_predicha, mascara_original)
        )

        total = 2 * verdaderos_positivos + falsos_positivos + falsos_negativos

        # Ambas máscaras están vacías.
        if total == 0:
            return 1.0

        # F1 = 2TP / (2TP + FP + FN)
        return 2 * verdaderos_positivos / total


@METRICS.register("panoptic_quality")
class PanopticQuality(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        (verdaderos_positivos, falsos_positivos, falsos_negativos, valores_iou) = (
            confusion_objetos(mascara_predicha, mascara_original, umbral=0.5)
        )

        total = verdaderos_positivos + 0.5 * falsos_positivos
        total += 0.5 * falsos_negativos

        # Ambas máscaras están vacías.
        if total == 0:
            return 1.0

        # PQ = suma(IoU) / (TP + 0.5FP + 0.5FN)
        return sum(valores_iou) / total


@METRICS.register("count_error")
class CountError(Metric):
    higher_is_better = False

    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:
        numero_predichas, _ = cv2.connectedComponents(
            mascara_predicha.astype(np.uint8), connectivity=8
        )
        numero_originales, _ = cv2.connectedComponents(
            mascara_original.astype(np.uint8), connectivity=8
        )

        # Error = |Número de predicciones - Número de originales|
        return float(abs(numero_predichas - numero_originales))
