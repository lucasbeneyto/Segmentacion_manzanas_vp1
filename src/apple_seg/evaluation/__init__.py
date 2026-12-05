"""BLOQUE 3 — Evaluación.

Compara la máscara predicha con la máscara de referencia y produce números
comparables entre combinaciones (preprocesador x segmentador).

Clase padre del bloque: `Metric`.
Funciones compartidas: `confusion` (TP/FP/FN/TN por píxel) y
`confusion_objetos` (emparejamiento de regiones por IoU), implementadas una
sola vez para que todas las métricas cuenten lo mismo.
Orquestador: `Evaluator`, que recorre predicciones y métricas y devuelve la
tabla larga de resultados; el pipeline le añade las columnas `fold` y `split`.

Métricas disponibles:
    pixel_metrics    : Accuracy, Precision, Recall, FPR, Specificity, IoU, Dice
    object_metrics   : ObjectPrecision, ObjectRecall, ObjectF1, PanopticQuality,
                       CountError
    distance_metrics : Hausdorff

Las métricas nuevas van en módulos de esta carpeta y se usan importándolas
desde `main.py`. Cada una fija su `name` como atributo de clase: es su
identificador en la tabla larga.
"""

from apple_seg.evaluation.base import Metric, confusion, confusion_objetos
from apple_seg.evaluation.evaluator import Evaluator

__all__ = ["Evaluator", "Metric", "confusion", "confusion_objetos"]
