"""Pipeline: une los tres bloques en un experimento reproducible.

Dos funciones públicas, una por fase de la metodología:

    cross_validate(...)  compara M preprocesadores x N segmentadores con
                         validación cruzada por bloques DENTRO de dev.
                         Sirve para ELEGIR. No toca test.
    final_test(...)      reajusta la combinación elegida sobre dev entero y la
                         mide UNA sola vez sobre test.

Separarlas es deliberado: hace imposible mirar test por accidente mientras se
comparan configuraciones.

Tabla larga (formato canónico de resultados), una fila por
(muestra, combinación, métrica):

    fold | split | sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

Cada ejecución escribe en results/runs/<nombre>/:
    metrics.csv   la tabla larga
    params.json   id y get_params() de cada componente, fecha y particiones usadas
Las tablas y figuras para la memoria las genera `reporting` a partir de metrics.csv.

Decisiones que el código debe respetar (ver docs/decisiones.md):
    - Las muestras se cargan a memoria UNA vez: ~280 MB para las 100 imágenes.
      El loader sigue siendo perezoso; es el pipeline el que materializa, y
      así el orden de los bucles no obliga a releer imágenes de disco.
    - El segmentador se copia (`copy.deepcopy`) antes de cada ajuste: `fit`
      guarda estado en el objeto, y reutilizarlo entre folds es fuga de datos.
    - El ajuste es POR COMBINACIÓN y sobre imágenes YA PREPROCESADAS: el
      segmentador debe aprender en el mismo espacio en el que luego segmenta.
    - Un fallo en una combinación se registra y no aborta el resto.

Los bloques no importan nada de aquí: la dependencia va pipeline -> bloques.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from apple_seg.core.types import Prediction, Sample
from apple_seg.evaluation.base import Metric
from apple_seg.preprocessing.base import Preprocessor
from apple_seg.segmentation.base import Segmenter

# Ubicación de los datos y de las salidas.
IMAGES_DIR = Path("data/raw/images")
MASKS_DIR = Path("data/raw/masks")
IMAGE_GLOB = "*.png"
SPLIT_PATH = Path("configs/split.json")
FOLDS_PATH = Path("configs/folds.json")
RESULTS_DIR = Path("results/runs")

COLUMNAS = (
    "fold",
    "split",
    "sample_id",
    "preprocessor_id",
    "segmenter_id",
    "metric",
    "value",
    "runtime_s",
)


# ------------------------------------------------------------------- fases


def cross_validate(
    nombre: str,
    preprocesadores: Sequence[Preprocessor],
    segmentadores: Sequence[Segmenter],
    metricas: Sequence[Metric],
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    """Validación cruzada por bloques de las M x N combinaciones, dentro de dev.

    Algoritmo:
        muestras = cargar_muestras(ids de dev)
        para cada fold i de FOLDS_PATH:
            train, val = muestras del fold
            para cada (pre, seg) en el producto preprocesadores x segmentadores:
                ajustado = _ajustar(seg, pre, train)      # copia + fit
                para cada muestra de val:
                    pred = run_single(muestra, pre, ajustado, fold=i)
                    filas += _evaluar(pred, muestra, metricas, split="val")
        _guardar_resultados(nombre, filas, componentes)

    Args:
        nombre: Nombre del experimento; también la carpeta en results/runs/.
        preprocesadores: Debe incluir la cadena vacía (`Chain([], "baseline")`).
        segmentadores: Los que tengan `requires_fit` se ajustan en cada fold.
        metricas: Todas se calculan sobre todas las combinaciones.
        limit: Usa solo las N primeras muestras de cada partición. Para
            comprobar rápido que todo encaja; nunca para resultados.

    Returns:
        Tabla larga con `split = "val"` en todas las filas.
    """
    raise NotImplementedError


def final_test(
    nombre: str,
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    metricas: Sequence[Metric],
) -> pd.DataFrame:
    """Medida final de la combinación elegida en `cross_validate`.

    Ajusta sobre dev ENTERO (train + val de todos los folds) y evalúa una
    única vez sobre test. Las filas salen con `fold = None` y `split = "test"`.

    Se llama una vez, al final del proyecto, con la configuración ya cerrada.
    Volver a elegir configuración después de mirar este resultado lo invalida.
    """
    raise NotImplementedError


# ------------------------------------------------------- piezas reutilizables
# Públicas porque son útiles para depurar un caso concreto desde un notebook.


def cargar_muestras(sample_ids: Sequence[str] | None = None, limit: int | None = None) -> list[Sample]:
    """Carga a memoria las muestras indicadas (todas si `sample_ids` es None).

    Construye un `DiskImageLoader` con IMAGES_DIR, MASKS_DIR e IMAGE_GLOB, y
    materializa la vista con `list(...)`.
    """
    raise NotImplementedError


def run_single(
    muestra: Sample,
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    fold: int | None = None,
) -> Prediction:
    """Aplica una combinación a una muestra y mide el tiempo de cómputo.

    imagen -> preprocesador -> segmentador.predict -> Prediction, con
    `runtime_s` = preprocesado + segmentación.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- internas


def _preprocesar(muestra: Sample, preprocesador: Preprocessor) -> Sample:
    """Copia de la muestra con la imagen preprocesada (`dataclasses.replace`)."""
    raise NotImplementedError


def _ajustar(
    segmentador: Segmenter, preprocesador: Preprocessor, muestras: Sequence[Sample]
) -> Segmenter:
    """Copia limpia del segmentador, ajustada sobre las muestras preprocesadas.

    Devuelve siempre una COPIA (`copy.deepcopy`), también si el segmentador no
    requiere ajuste: el original que viene de `main.py` no se toca nunca.
    """
    raise NotImplementedError


def _evaluar(
    prediccion: Prediction, muestra: Sample, metricas: Sequence[Metric], split: str
) -> list[dict]:
    """Una fila de la tabla larga por métrica, con las columnas de COLUMNAS.

    Delega en `evaluation.Evaluator.evaluate_one`, que calcula las métricas y,
    para las métricas por objetos, añade los recuentos object_tp/fp/fn que
    `Evaluator.summarize` necesita para el valor global. Aquí solo se añaden
    las columnas `fold` (de `prediccion.fold`) y `split`.
    """
    raise NotImplementedError


def _guardar_resultados(
    nombre: str,
    tabla: pd.DataFrame,
    preprocesadores: Sequence[Preprocessor],
    segmentadores: Sequence[Segmenter],
    metricas: Sequence[Metric],
) -> Path:
    """Escribe metrics.csv y params.json en RESULTS_DIR / nombre. Devuelve la carpeta."""
    raise NotImplementedError
