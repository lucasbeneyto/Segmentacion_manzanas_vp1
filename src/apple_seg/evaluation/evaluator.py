"""Orquestador del bloque de evaluación: `Evaluator`.

Recibe predicciones y métricas y produce la TABLA LARGA de resultados, que es
el formato canónico de salida del proyecto:

    sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

Todo lo demás (tablas resumen, ranking, gráficos) se deriva de esa tabla en el
bloque de reporting. Mantener un único formato intermedio evita que cada
persona del equipo invente el suyo.
"""

import numpy as np

from apple_seg.core.types import Prediction, Sample
from apple_seg.evaluation.base import Metric


class Evaluator:
    def __init__(self, metricas: list[Metric]):
        self.metricas = metricas

    # Evaluamos una predicción.
    def evaluate_one(self, prediccion: Prediction, muestra: Sample) -> list[dict]:
        mascara_original = muestra.gt_mask
        mascara_predicha = prediccion.pred_mask
        resultados = []

        # No existe máscara original.
        if mascara_original is None:
            return resultados

        # Calculamos todas las métricas.
        for metrica in self.metricas:
            valor = metrica(mascara_predicha, mascara_original)

            # Excluimos los resultados no válidos.
            if np.isnan(valor):
                continue

            resultados.append(
                {
                    "sample_id": prediccion.sample_id,
                    "preprocessor_id": prediccion.preprocessor_id,
                    "segmenter_id": prediccion.segmenter_id,
                    "metric": metrica.id,
                    "value": valor,
                    "runtime_s": prediccion.runtime_s,
                }
            )

        return resultados

    # Evaluamos todas las predicciones.
    def evaluate(
        self, predicciones: list[Prediction], muestras: dict[str, Sample]
    ) -> list[dict]:
        resultados = []

        for prediccion in predicciones:
            muestra = muestras[prediccion.sample_id]
            resultados.extend(self.evaluate_one(prediccion, muestra))

        return resultados

    # Resumimos los resultados de cada combinación.
    def summarize(self, resultados: list[dict]) -> list[dict]:
        grupos = {}
        resumen = []
        metricas = {metrica.id: metrica for metrica in self.metricas}

        # Agrupamos por preprocesador, segmentador y métrica.
        for resultado in resultados:
            combinacion = (
                resultado["preprocessor_id"],
                resultado["segmenter_id"],
                resultado["metric"],
            )

            if combinacion not in grupos:
                grupos[combinacion] = []

            grupos[combinacion].append(resultado["value"])

        # Calculamos las estadísticas de cada métrica.
        for (preprocesador, segmentador, nombre_metrica), valores in grupos.items():
            # Comprobamos si es mejor un valor mayor o menor.
            if metricas[nombre_metrica].higher_is_better:
                mejor = max(valores)
                peor = min(valores)
            else:
                mejor = min(valores)
                peor = max(valores)

            resumen.append(
                {
                    "preprocessor_id": preprocesador,
                    "segmenter_id": segmentador,
                    "metric": nombre_metrica,
                    "mean": float(np.mean(valores)),
                    "std": float(np.std(valores)),
                    "median": float(np.median(valores)),
                    "best": mejor,
                    "worst": peor,
                }
            )

        return resumen
