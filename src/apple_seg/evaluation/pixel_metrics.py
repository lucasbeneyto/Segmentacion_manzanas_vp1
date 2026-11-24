from apple_seg.core.registry import METRICS
from apple_seg.core.types import Mask
from apple_seg.evaluation.base import Metric, confusion


@METRICS.register("accuracy")
class Accuracy(Metric):
    higher_is_better = True

    def compute(self, pred: Mask, gt: Mask) -> float:

        if not pred.any() and not gt.any():
            return 1.0

        if not pred.any() or not gt.any():
            return 0.0

        tp, fp, fn, tn = confusion(pred, gt)

        total = tp + fp + fn + tn

        return (tp + tn) / total
