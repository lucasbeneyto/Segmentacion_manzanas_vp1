"""Orquestador del bloque de evaluación: `Evaluator`.

Recibe predicciones y métricas y produce la TABLA LARGA de resultados, que es
el formato canónico de salida del proyecto:

    fold | split | sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

donde `split` es 'train', 'val' o 'test' y `fold` es el índice del fold de
validación cruzada (None en la pasada final sobre `test`). Sin esas dos
columnas no se puede calcular la desviación entre folds, que es el número que
dice si una configuración gana de verdad o por azar.

Todo lo demás (tablas resumen, ranking, gráficos) se deriva de esa tabla en el
bloque de reporting. Mantener un único formato intermedio evita que cada
persona del equipo invente el suyo.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from apple_seg.core.types import Prediction, Sample
from apple_seg.evaluation.base import Metric


class Evaluator:
    """Calcula todas las métricas sobre todas las predicciones.

    Args:
        metrics: Métricas a aplicar (cualquier subclase de Metric).
        skip_empty_gt: Si True, excluye del promedio las imágenes sin manzanas.
    """

    def __init__(self, metrics: Sequence[Metric], skip_empty_gt: bool = False) -> None:
        self.metrics = list(metrics)
        self.skip_empty_gt = skip_empty_gt

    def evaluate_one(
        self, prediction: Prediction, sample: Sample, split: str = "test"
    ) -> list[dict]:
        """Evalúa una predicción y devuelve una fila por métrica.

        El número de fold no se pasa aquí: viaja dentro de `prediction.fold`.
        """
        raise NotImplementedError

    def evaluate(
        self,
        predictions: Iterable[Prediction],
        samples: dict[str, Sample],
        split: str = "test",
    ) -> pd.DataFrame:
        """Tabla larga con una fila por (muestra, combinación, métrica)."""
        raise NotImplementedError

    def summarize(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Agrega la tabla larga por combinación usando `Metric.aggregate`.

        Devuelve media y desviación típica por (preprocesador, segmentador,
        métrica) sobre las IMÁGENES de la tabla recibida. Es lo que se usa en
        la pasada final sobre `test`, donde no hay folds.
        """
        raise NotImplementedError

    def summarize_cv(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Agrega en DOS etapas la tabla larga de una validación cruzada.

        1. media de cada métrica sobre las imágenes de cada fold -> k valores
        2. media y desviación típica sobre esos k valores

        No es lo mismo que `summarize`. La desviación que importa al comparar
        configuraciones es la que hay ENTRE FOLDS, porque mide si la
        configuración es estable; la desviación entre imágenes solo mide lo
        distintas que son las fotos entre sí.
        """
        raise NotImplementedError
