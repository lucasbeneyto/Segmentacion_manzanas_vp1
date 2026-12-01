"""BLOQUE 3 — Evaluación.

Compara la máscara predicha con la máscara de referencia y produce números
comparables entre combinaciones (preprocesador x segmentador).

Clase padre del bloque: `Metric`.
Orquestador: `Evaluator`, que recorre predicciones y métricas y devuelve la
tabla larga de resultados.

Los módulos con las métricas reales los añade el equipo; cada una se registra
sola con el decorador @METRICS.register y su módulo debe importarse aquí abajo
para que el registro la conozca. `EJEMPLO_metrica.py` es la plantilla a copiar;
no forma parte del sistema final.
"""

"""Bloque de evaluación de la segmentación."""

from apple_seg.evaluation import distance_metrics, object_metrics, pixel_metrics  # noqa: F401
from apple_seg.evaluation.base import Metric, confusion, confusion_objetos
from apple_seg.evaluation.evaluator import Evaluator

__all__ = ["Evaluator", "Metric", "confusion", "confusion_objetos"]
