"""Tablas y figuras para la memoria y la defensa.

Consume únicamente la tabla larga que produce `pipeline` y no vuelve a calcular
métricas: cualquier tabla o figura se regenera desde el metrics.csv de un run.

Contiene solo lo que va a la memoria:
    tabla_cv           media ± desviación ENTRE FOLDS por combinación. Es la
                       tabla con la que se ELIGE configuración.
    tabla_test         la medida final sobre test.
    exportar_tabla     a CSV y Markdown, para pegar en el documento.
    boxplot            distribución por imagen de una métrica: ¿es bueno de
                       media o solo en casos fáciles?
    panel_cualitativo  una imagen con su predicción y el mapa de errores.

Convención de color del mapa de errores (igual en todas las figuras):
    verde = TP (acierto), rojo = FP (falsa alarma), azul = FN (fruto perdido).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from apple_seg.core.types import Image, Mask, Prediction, Sample
from apple_seg.evaluation.base import Metric
from apple_seg.evaluation.evaluator import METRICAS_OBJETOS, Evaluator
from apple_seg.evaluation.object_metrics import ObjectF1, ObjectPrecision, ObjectRecall


# ------------------------------------------------------------------- tablas


def tabla_cv(
    tabla: pd.DataFrame, metrica_principal: Metric | None = None, decimales: int | None = 3
) -> pd.DataFrame:
    """Devuelve la media y la desviación entre folds para cada combinación y métrica.

    Agrega en dos etapas:
        1. media de cada métrica sobre las imágenes de cada fold -> k valores
        2. media y desviación típica sobre esos k valores

    Primero sacamos una media por fold. La desviación de esas medias nos
    sirve para ver si el resultado cambia mucho de un fold a otro.

    Args:
        tabla: Tabla larga de `cross_validate` (filas con `split = "val"`).
        metrica_principal: Si se da, ordena las filas por ella respetando su
            `higher_is_better`. La primera fila es la configuración ganadora.
        decimales: Redondeo de la tabla resultante.

    Returns:
        Una fila por combinación (índice: preprocessor_id, segmenter_id) y, por
        cada métrica, dos columnas: (métrica, "media") y (métrica, "std").

    Para las métricas por objetos esto es la media de los valores POR IMAGEN.
    El valor global (TP, FP y FN sumados sobre todas las imágenes) lo da
    `evaluation.Evaluator.summarize`.
    """
    val = tabla[tabla["split"] == "val"] if "split" in tabla.columns else tabla
    if val.empty:
        raise ValueError("La tabla no tiene filas de validación (split = 'val').")

    combinacion = ["preprocessor_id", "segmenter_id"]
    # Etapa 1: media de cada métrica sobre las imágenes de cada fold
    por_fold = val.groupby(combinacion + ["metric", "fold"], sort=False)["value"].mean()
    # Etapa 2: media y desviacion típica muestral (ddof=1) entre folds
    resumen = por_fold.groupby(level=[0, 1, 2], sort=False).agg(["mean", "std"])
    resumen.columns = ["media", "std"]

    # Las métricas pasan del índice a las columnas: (métrica, media o std)
    ancha = resumen.unstack("metric")
    ancha.columns = ancha.columns.swaplevel(0, 1)
    orden_metricas = list(dict.fromkeys(val["metric"]))  # orden de aparicion
    ancha = ancha.reindex(
        columns=pd.MultiIndex.from_product([orden_metricas, ["media", "std"]])
    )

    if metrica_principal is not None:
        if metrica_principal.id not in orden_metricas:
            raise ValueError(
                f"La métrica principal '{metrica_principal.id}' no está en la tabla: {orden_metricas}"
            )
        ancha = ancha.sort_values(
            (metrica_principal.id, "media"), ascending=not metrica_principal.higher_is_better
        )
    return ancha if decimales is None else ancha.round(decimales)


def ordenar_media_armonica(tabla: pd.DataFrame) -> pd.DataFrame:
    """Ordena por media armónica y resuelve los empates con la menor métrica y los ids."""
    # A igual media armónica, se prefiere el mayor valor de la métrica más baja
    # Los identificadores dejan fijo el orden si sigue el empate
    return tabla.sort_values(
        [("media_armonica", "valor"), ("media_armonica", "minimo"),
         "preprocessor_id", "segmenter_id"],
        ascending=[False, False, True, True],
    )


def clasificaciones_cv(
    tabla: pd.DataFrame,
    validacion: set[tuple[int, str]],
    combinaciones: set[tuple[str, str]],
    metricas: Sequence[Metric],
) -> dict[str, pd.DataFrame]:
    """Clasificaciones por IoU, F1 global y su media armónica en validación."""
    ejes = ["preprocessor_id", "segmenter_id"]
    muestra = ["fold", "sample_id"]
    recuentos = ["object_tp", "object_fp", "object_fn"]
    columnas = [*ejes, *muestra, "split", "metric", "value", *recuentos]
    if not set(columnas) <= set(tabla.columns):
        raise ValueError("El CSV no tiene todas las columnas de validación y recuentos.")

    val = tabla[tabla["split"] == "val"]
    por_id = {metrica.id: metrica for metrica in metricas}
    # Una fila por combinacion, fold, imagen y métrica
    # FPR y Hausdorff pueden faltar para una imagen si no están definidas
    obligatorias = set(por_id) - {"fpr", "hausdorff"}
    if val.duplicated([*ejes, *muestra, "metric"]).any():
        raise ValueError("Hay métricas duplicadas para una misma combinación e imagen.")
    if set(val[ejes].itertuples(index=False, name=None)) != combinaciones:
        raise ValueError("Las combinaciones del CSV no coinciden con las esperadas.")
    if not set(val["metric"]) <= set(por_id) or val["value"].isna().any():
        raise ValueError("El CSV contiene métricas desconocidas o valores vacíos.")
    valores_iou = val.loc[val["metric"] == "iou", "value"]
    if not pd.api.types.is_numeric_dtype(valores_iou) or not valores_iou.between(0, 1).all():
        raise ValueError("Los valores de IoU deben ser finitos y estar entre 0 y 1.")

    # Cobertura por métrica: las obligatorias deben tener todos los pares (fold, imagen)
    # Las demás pueden tener menos pares, pero ninguno de fuera de la validacion
    for (pre, seg), grupo in val.groupby(ejes, sort=False):
        por_metrica = {
            nombre: set(filas[muestra].itertuples(index=False, name=None))
            for nombre, filas in grupo.groupby("metric", sort=False)
        }
        if any(por_metrica.get(nombre) != validacion for nombre in obligatorias) or any(
            not ids <= validacion for ids in por_metrica.values()
        ):
            raise ValueError(f"Cobertura de validación incompatible para {pre}+{seg}.")

    # Recuentos repetidos en tres métricas: basta la fila de F1 de cada imagen
    objetos = val[val["metric"] == "object_f1"]
    # Los valores no numericos pasan a NaN para detectarlos en la misma comprobacion
    conteos = objetos[recuentos].apply(pd.to_numeric, errors="coerce")
    if not ((conteos >= 0) & (conteos < float("inf")) & (conteos % 1 == 0)).all().all():
        raise ValueError("Los recuentos por objeto deben ser enteros no negativos y finitos.")
    objetos = objetos.assign(**{columna: conteos[columna].map(int) for columna in recuentos})
    # El evaluador agrupa por métrica: se le pasan los mismos recuentos para las tres
    filas = objetos.to_dict("records")
    for nombre in METRICAS_OBJETOS:
        if nombre != "object_f1":
            filas.extend(objetos.assign(metric=nombre).to_dict("records"))
    evaluador = Evaluator([ObjectPrecision(), ObjectRecall(), ObjectF1()])
    # El resumen usa los recuentos para el valor global, no los valores por imagen
    globales = pd.DataFrame(evaluador.summarize(filas))
    valores = globales.pivot(index=ejes, columns="metric", values="global_value")
    valores.columns = pd.MultiIndex.from_product([valores.columns, ["global"]])
    totales = globales[globales["metric"] == "object_f1"].set_index(ejes)[recuentos]
    totales.columns = pd.MultiIndex.from_product([recuentos, ["total"]])

    # Juntamos las medias de CV, los valores globales y los recuentos de cada combinacion
    # Redondeamos solo al mostrar la tabla para no crear empates
    resumen = tabla_cv(val, decimales=None).join(valores).join(totales)
    iou = resumen[("iou", "media")]
    f1 = resumen[("object_f1", "global")]
    if not iou.between(0, 1).all() or not f1.between(0, 1).all():
        raise ValueError("IoU medio y Object F1 global deben ser finitos y estar entre 0 y 1.")
    suma = iou + f1
    # H = 2 * IoU * F1 / (IoU + F1); si ambos son cero, H = 0
    resumen[("media_armonica", "valor")] = 2 * iou * f1 / suma.where(suma != 0, 1)
    resumen[("media_armonica", "minimo")] = resumen[[iou.name, f1.name]].min(axis=1)
    return {
        "iou": resumen.sort_values(
            ("iou", "media"), ascending=not por_id["iou"].higher_is_better, kind="stable"
        ),
        "object_f1": resumen.sort_values(
            ("object_f1", "global"),
            ascending=not por_id["object_f1"].higher_is_better,
            kind="stable",
        ),
        "media_armonica": ordenar_media_armonica(resumen),
    }


def tabla_test(tabla: pd.DataFrame, decimales: int = 3) -> pd.DataFrame:
    """Combinación x métrica con media ± desviación sobre las imágenes de test."""
    raise NotImplementedError


def exportar_tabla(
    df: pd.DataFrame, ruta: str | Path, formatos: Sequence[str] = ("csv", "md")
) -> list[Path]:
    """Exporta una tabla a los formatos indicados. `ruta` va sin extensión."""
    raise NotImplementedError


# ------------------------------------------------------------------ figuras


def boxplot(tabla: pd.DataFrame, metrica: str, ruta: str | Path) -> Path:
    """Diagrama de caja de una métrica por combinación (una caja por combinación)."""
    raise NotImplementedError


def superponer_mascara(imagen: Image, mascara: Mask, alpha: float = 0.45) -> Image:
    """Imagen BGR con la máscara superpuesta en semitransparencia."""
    raise NotImplementedError


def mapa_errores(pred: Mask, gt: Mask) -> Image:
    """Imagen BGR con TP en verde, FP en rojo y FN en azul."""
    raise NotImplementedError


def panel_cualitativo(
    muestra: Sample, predicciones: Sequence[Prediction], ruta: str | Path
) -> Path:
    """Panel de una imagen: una fila por combinación con
    [original | máscara predicha | superposición | mapa de errores].

    Es la figura que mejor explica por qué un método falla, y la más útil en
    la defensa.
    """
    raise NotImplementedError
