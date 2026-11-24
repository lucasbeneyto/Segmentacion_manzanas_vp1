from apple_seg.core.registry import METRICS
from apple_seg.core.types import Mask
from apple_seg.evaluation.base import Metric, confusion


# Exactitud
@METRICS.register("accuracy")
class Accuracy(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # Accuracy = (TP + TN) / (TP + TN + FP + FN)
        return (verdaderos_positivos + verdaderos_negativos) / (
            verdaderos_positivos
            + verdaderos_negativos
            + falsos_positivos
            + falsos_negativos
        )


# Precisión
@METRICS.register("precision")
class Precision(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # Precision = TP / (TP + FP)
        return verdaderos_positivos / (verdaderos_positivos + falsos_positivos)


# Sensibilidad
@METRICS.register("recall")
class Recall(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # Recall = TP / (TP + FN)
        return verdaderos_positivos / (verdaderos_positivos + falsos_negativos)


# Tasa de falsos positivos
@METRICS.register("fpr")
class FPR(Metric):
    higher_is_better = False

    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # No hay píxeles de fondo en la máscara original.
        if falsos_positivos + verdaderos_negativos == 0:
            return 0.0

        # FPR = FP / (FP + TN)
        return falsos_positivos / (falsos_positivos + verdaderos_negativos)


# Especificidad
@METRICS.register("specificity")
class Specificity(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # No hay píxeles de fondo en la máscara original.
        if verdaderos_negativos + falsos_positivos == 0:
            return 1.0

        # Specificity = TN / (TN + FP)
        return verdaderos_negativos / (verdaderos_negativos + falsos_positivos)


# Intersección sobre unión
@METRICS.register("iou")
class IoU(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # IoU = TP / (TP + FP + FN)
        return verdaderos_positivos / (
            verdaderos_positivos + falsos_positivos + falsos_negativos
        )


# Coeficiente de Dice
@METRICS.register("dice")
class Dice(Metric):
    def compute(self, mascara_predicha: Mask, mascara_original: Mask) -> float:

        # Ambas máscaras vacías.
        if not mascara_predicha.any() and not mascara_original.any():
            return 1.0

        # Solo una máscara vacía.
        if not mascara_predicha.any() or not mascara_original.any():
            return 0.0

        (
            verdaderos_positivos,
            falsos_positivos,
            falsos_negativos,
            verdaderos_negativos,
        ) = confusion(mascara_predicha, mascara_original)

        # Dice = 2 * TP / (2 * TP + FP + FN)
        return (2 * verdaderos_positivos) / (
            2 * verdaderos_positivos + falsos_positivos + falsos_negativos
        )
