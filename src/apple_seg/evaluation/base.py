"""Contrato del bloque de evaluación: la clase padre `Metric`.

`compute` compara dos máscaras booleanas del mismo tamaño y devuelve un
`float` por imagen. Por defecto, `aggregate` saca la media. Para calcular
una métrica global como el IoU del conjunto, se pueden acumular los recuentos
antes de aplicar la fórmula. `higher_is_better` indica cómo ordenar y resaltar
los resultados en las tablas.

Cada métrica decide qué valor dar cuando una máscara está vacía. Si no se
puede calcular y no hay un valor definido para ese caso, devuelve `NaN` y
el evaluador deja ese resultado fuera del resumen.

En estas imágenes hay mucho fondo y varias manzanas de tamaños distintos.
Por eso, además de medir el acierto por píxel, interesa ver qué regiones
se detectan.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from apple_seg.core.types import Mask, check_same_shape


class Metric(ABC):
    """Clase base de las métricas.

    Cada métrica implementa `compute`. Si necesita un resumen distinto de la
    media por imagen, puede definir su propio `aggregate`.

    Args:
        name: Nombre de la métrica en las tablas. Las métricas del proyecto lo
            fijan como atributo de clase (`name = "iou"`), porque el Evaluator
            reconoce las métricas por objetos por ese nombre. Si no hay ninguno,
            el de la clase (más sus parámetros, si los tiene).
        **params: Parámetros de la métrica.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia)
    name: str | None = None
    higher_is_better: bool = True

    def __init__(self, name: str | None = None, **params: Any) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = params

    @abstractmethod
    def compute(self, pred: Mask, gt: Mask) -> float:
        """Valor de la métrica para un par (predicción, referencia)."""

    def __call__(self, pred: Mask, gt: Mask) -> float:
        check_same_shape(pred, gt)
        return self.compute(pred, gt)

    def aggregate(self, values: Sequence[float]) -> float:
        """Resumen del conjunto. Por defecto, media aritmética."""
        return float(np.mean(values)) if len(values) else float("nan")

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)

    @property
    def id(self) -> str:
        """Identificador de la métrica: es el valor de la columna `metric` de la tabla larga."""
        if self.name:
            return self.name
        if not self.params:
            return type(self).__name__
        args = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{type(self).__name__}({args})"

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.id}>"


def confusion(
    mascara_predicha: Mask, mascara_original: Mask
) -> tuple[int, int, int, int]:
    check_same_shape(mascara_predicha, mascara_original)

    # Recuentos por píxel: TP, FP, FN y TN
    verdaderos_positivos = int(np.count_nonzero(mascara_predicha & mascara_original))
    falsos_positivos = int(np.count_nonzero(mascara_predicha & ~mascara_original))
    falsos_negativos = int(np.count_nonzero(~mascara_predicha & mascara_original))
    verdaderos_negativos = int(np.count_nonzero(~mascara_predicha & ~mascara_original))

    return (
        verdaderos_positivos,
        falsos_positivos,
        falsos_negativos,
        verdaderos_negativos,
    )


def confusion_objetos(
    mascara_predicha: Mask, mascara_original: Mask, umbral: float = 0.25
) -> tuple[int, int, int, list[float]]:

    check_same_shape(mascara_predicha, mascara_original)

    # Componentes con conectividad 8 para incluir las uniones diagonales
    numero_predichas, etiquetas_predichas, datos_predichos, _ = (
        cv2.connectedComponentsWithStats(
            mascara_predicha.astype(np.uint8), connectivity=8
        )
    )
    numero_originales, etiquetas_originales, datos_originales, _ = (
        cv2.connectedComponentsWithStats(
            mascara_original.astype(np.uint8), connectivity=8
        )
    )

    # El recuento de componentes incluye la etiqueta 0 del fondo
    numero_predichas -= 1
    numero_originales -= 1

    areas_predichas = datos_predichos[:, cv2.CC_STAT_AREA]
    areas_originales = datos_originales[:, cv2.CC_STAT_AREA]

    # Parejas de etiquetas donde ambas máscaras tienen fruto
    coincidencias = mascara_predicha & mascara_original

    parejas = np.column_stack(
        (etiquetas_predichas[coincidencias], etiquetas_originales[coincidencias])
    ).astype(np.int32)

    # Cada aparicion de una pareja suma un píxel a su interseccion
    parejas, intersecciones = np.unique(parejas, axis=0, return_counts=True)

    candidatos = []

    # IoU = interseccion / (área predicha + área original − interseccion)
    for (predicha, original), interseccion in zip(parejas, intersecciones):
        union = areas_predichas[predicha] + areas_originales[original]
        union -= interseccion
        iou = float(interseccion / union)

        if iou > umbral:
            candidatos.append((iou, predicha, original))

    # Parejas por IoU de mayor a menor para resolver primero las mejores coincidencias
    candidatos.sort(reverse=True)

    predichas_acertadas = set()
    originales_acertadas = set()
    valores_iou = []

    # Cada región solo puede emparejarse una vez para evitar duplicar aciertos
    for iou, predicha, original in candidatos:
        if predicha in predichas_acertadas:
            continue
        if original in originales_acertadas:
            continue

        predichas_acertadas.add(predicha)
        originales_acertadas.add(original)
        valores_iou.append(iou)

    # Los objetos que quedan sin pareja cuentan como FP en prediccion o FN en referencia
    verdaderos_positivos = len(valores_iou)
    falsos_positivos = numero_predichas - verdaderos_positivos
    falsos_negativos = numero_originales - verdaderos_positivos

    return verdaderos_positivos, falsos_positivos, falsos_negativos, valores_iou
