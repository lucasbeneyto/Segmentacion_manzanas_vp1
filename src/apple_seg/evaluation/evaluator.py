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
from apple_seg.evaluation.base import Metric, confusion_objetos

METRICAS_OBJETOS = ("object_precision", "object_recall", "object_f1")


class Evaluator:
    def __init__(self, metricas: list[Metric]):
        self.metricas = metricas

    # Evaluamos una predicción.
    # Evaluamos una predicción.
    def evaluate_one(self, prediccion: Prediction, muestra: Sample) -> list[dict]:
        mascara_original = muestra.gt_mask
        mascara_predicha = prediccion.pred_mask
        resultados = []
        recuentos = {}

        # No existe máscara original.
        if mascara_original is None:
            return resultados

        # Calculamos todas las métricas.
        for metrica in self.metricas:
            valor = metrica(mascara_predicha, mascara_original)

            # Excluimos los resultados no válidos.
            if np.isnan(valor):
                continue

            resultado = {
                "sample_id": prediccion.sample_id,
                "preprocessor_id": prediccion.preprocessor_id,
                "segmenter_id": prediccion.segmenter_id,
                "metric": metrica.id,
                "value": valor,
                "runtime_s": prediccion.runtime_s,
            }

            # Guardamos los aciertos y errores por objetos.
            if metrica.id in METRICAS_OBJETOS:
                if not recuentos:
                    (
                        verdaderos_positivos,
                        falsos_positivos,
                        falsos_negativos,
                        _,
                    ) = confusion_objetos(mascara_predicha, mascara_original)

                    recuentos = {
                        "object_tp": verdaderos_positivos,
                        "object_fp": falsos_positivos,
                        "object_fn": falsos_negativos,
                    }

                resultado.update(recuentos)

            resultados.append(resultado)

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

            grupos[combinacion].append(resultado)

        for (preprocesador, segmentador, nombre_metrica), grupo in grupos.items():
            valores = [resultado["value"] for resultado in grupo]

            # Comprobamos si es mejor un valor mayor o menor.
            if metricas[nombre_metrica].higher_is_better:
                mejor = max(valores)
                peor = min(valores)
            else:
                mejor = min(valores)
                peor = max(valores)

            resultado = {
                "preprocessor_id": preprocesador,
                "segmenter_id": segmentador,
                "metric": nombre_metrica,
                "mean": float(np.mean(valores)),
                "std": float(np.std(valores)),
                "median": float(np.median(valores)),
                "best": mejor,
                "worst": peor,
            }

            # Calculamos las métricas globales por objetos.
            if nombre_metrica in METRICAS_OBJETOS:
                verdaderos_positivos = sum(fila["object_tp"] for fila in grupo)
                falsos_positivos = sum(fila["object_fp"] for fila in grupo)
                falsos_negativos = sum(fila["object_fn"] for fila in grupo)

                if nombre_metrica == "object_precision":
                    # Precision global = TP / (TP + FP)
                    numerador = verdaderos_positivos
                    denominador = verdaderos_positivos + falsos_positivos

                elif nombre_metrica == "object_recall":
                    # Recall global = TP / (TP + FN)
                    numerador = verdaderos_positivos
                    denominador = verdaderos_positivos + falsos_negativos

                else:
                    # F1 global = 2TP / (2TP + FP + FN)
                    numerador = 2 * verdaderos_positivos
                    denominador = numerador + falsos_positivos + falsos_negativos

                # Evitamos dividir entre cero.
                if denominador == 0:
                    valor_global = float(falsos_positivos + falsos_negativos == 0)
                else:
                    valor_global = numerador / denominador

                resultado.update(
                    {
                        "object_tp": verdaderos_positivos,
                        "object_fp": falsos_positivos,
                        "object_fn": falsos_negativos,
                        "global_value": valor_global,
                    }
                )

            resumen.append(resultado)

        return resumen
