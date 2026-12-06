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


# ------------------------------------------------------------------- tablas


def tabla_cv(
    tabla: pd.DataFrame, metrica_principal: Metric | None = None, decimales: int = 3
) -> pd.DataFrame:
    """Combinación x métrica con media ± desviación ENTRE FOLDS.

    Agrega en dos etapas:
        1. media de cada métrica sobre las imágenes de cada fold -> k valores
        2. media y desviación típica sobre esos k valores

    No es lo mismo que agregar todas las filas de golpe: la desviación entre
    folds mide si la configuración es estable; la desviación entre imágenes
    solo mide lo distintas que son las fotos.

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
    # Etapa 1: media de cada métrica sobre las imágenes de cada fold.
    por_fold = val.groupby(combinacion + ["metric", "fold"], sort=False)["value"].mean()
    # Etapa 2: media y desviación típica (muestral, ddof=1) de esos k valores.
    resumen = por_fold.groupby(level=[0, 1, 2], sort=False).agg(["mean", "std"])
    resumen.columns = ["media", "std"]

    # Formato ancho: una fila por combinación y, por métrica, (media, std).
    ancha = resumen.unstack("metric")
    ancha.columns = ancha.columns.swaplevel(0, 1)
    orden_metricas = list(dict.fromkeys(val["metric"]))  # orden de aparición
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
    return ancha.round(decimales)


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
