"""Cálculo y resumen de métricas para las predicciones.

El evaluador guarda una fila por predicción y métrica:

    sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

Las tablas resumen, las clasificaciones y los gráficos parten de estas filas.
"""

import numpy as np

from apple_seg.core.types import Prediction, Sample
from apple_seg.evaluation.base import Metric, confusion_objetos

METRICAS_OBJETOS = ("object_precision", "object_recall", "object_f1")


class Evaluator:
    def __init__(self, metricas: list[Metric]):
        self.metricas = metricas

    def evaluate_one(self, prediccion: Prediction, muestra: Sample) -> list[dict]:
        """Devuelve las métricas definidas para la muestra, o una lista vacía sin referencia."""
        mascara_original = muestra.gt_mask
        mascara_predicha = prediccion.pred_mask
        resultados = []
        recuentos = {}

        # Sin máscara original no hay referencia para evaluar
        if mascara_original is None:
            return resultados

        for metrica in self.metricas:
            valor = metrica(mascara_predicha, mascara_original)

            # Sin fila para métricas no definidas en la imagen, como Hausdorff sin contorno
            if np.isnan(valor):
                continue

            # Una fila por métrica con los identificadores de muestra y configuracion
            resultado = {
                "sample_id": prediccion.sample_id,
                "preprocessor_id": prediccion.preprocessor_id,
                "segmenter_id": prediccion.segmenter_id,
                "metric": metrica.id,
                "value": valor,
                "runtime_s": prediccion.runtime_s,
            }

            # Los mismos TP, FP y FN se guardan en las filas de precision, recall y F1
            # para calcular después los valores globales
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

    def evaluate(
        self, predicciones: list[Prediction], muestras: dict[str, Sample]
    ) -> list[dict]:
        resultados = []

        for prediccion in predicciones:
            muestra = muestras[prediccion.sample_id]
            resultados.extend(self.evaluate_one(prediccion, muestra))

        return resultados

    def summarize(self, resultados: list[dict]) -> list[dict]:
        """Resume cada métrica por combinación y añade los valores globales de objetos."""
        grupos = {}
        resumen = []
        metricas = {metrica.id: metrica for metrica in self.metricas}

        # Agrupacion por preprocesador, segmentador y métrica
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

            # En métricas de error o distancia, un valor menor es mejor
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

            # Valor global a partir de TP, FP y FN sumados sobre todas las imágenes,
            # distinto de la media por imagen guardada arriba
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

                # Si el denominador es 0: 1 cuando no hay objetos ni errores, 0 en otro caso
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
