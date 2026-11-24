"""Motor del pipeline: `ExperimentRunner`.

Es el corazón del proyecto. Flujo de una ejecución:

    1. Carga el dataset con el ImageLoader de la configuración.
    2. Validación cruzada dentro de `dev`: por cada fold, ajusta (fit) los
       segmentadores sobre su `train` y los evalúa sobre su `val`. De aquí
       salen la media y la desviación ENTRE FOLDS con las que se comparan
       las configuraciones.
    3. Pasada final: reajusta la configuración elegida sobre `dev` entero y la
       mide UNA sola vez sobre `test`.
    4. En cada paso, para cada combinación (preprocesador, segmentador) e imagen:
         imagen -> preprocesador.apply -> segmentador.predict -> Prediction
       midiendo el tiempo de cómputo.
    5. Pasa las predicciones al Evaluator -> tabla larga de métricas.
    6. Escribe en results/runs/<run_name>/: config, tablas, máscaras y figuras.

Con `split.k_folds: null` en el YAML se salta el paso 2 y se ajusta una sola
vez sobre `dev`, que es el flujo simple sin validación cruzada.

Garantías que debe cumplir y que conviene no romper al modificarlo:
    - Determinismo: misma configuración -> mismos resultados (semillas fijadas).
    - Aislamiento: un fallo en una combinación se registra y no aborta el resto.
    - Aislamiento ENTRE FOLDS: los segmentadores se reconstruyen en cada fold.
      Reutilizar la misma instancia arrastra los parámetros ajustados en el
      fold anterior, y eso es fuga de datos silenciosa (ver `_build_components`).
    - Trazabilidad: todo resultado es reconstruible desde el config.yaml del run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apple_seg.core.config import ExperimentConfig
from apple_seg.core.types import Prediction, Sample
from apple_seg.preprocessing.base import Preprocessor
from apple_seg.segmentation.base import Segmenter


class ExperimentRunner:
    """Ejecuta un experimento completo definido por una `ExperimentConfig`."""

    def __init__(self, config: ExperimentConfig) -> None:
        raise NotImplementedError

    def run(self) -> pd.DataFrame:
        """Ejecuta todas las combinaciones y devuelve la tabla larga de métricas.

        Efectos: crea la carpeta del run y escribe tablas, máscaras y figuras.
        """
        raise NotImplementedError

    def run_cv(self) -> pd.DataFrame:
        """Validación cruzada sobre los folds de `dev`.

        Devuelve la tabla larga con las columnas `fold` y `split` rellenas.
        Es la tabla con la que se comparan configuraciones; `test` no se toca.
        """
        raise NotImplementedError

    def run_fold(self, fold_index: int, fold: dict[str, list[str]]) -> pd.DataFrame:
        """Ejecuta un fold: fit sobre su `train`, métricas sobre su `val`."""
        raise NotImplementedError

    def run_test(self, preprocessor_id: str, segmenter_id: str) -> pd.DataFrame:
        """Pasada final de la configuración elegida sobre `test`.

        Reajusta sobre `dev` ENTERO (todos los folds juntos) y mide una única
        vez. Las filas salen con `fold = None` y `split = "test"`.
        """
        raise NotImplementedError

    def run_single(
        self, sample: Sample, preprocessor: Preprocessor, segmenter: Segmenter
    ) -> Prediction:
        """Aplica una combinación a una muestra y mide el tiempo de cómputo.

        Es también el punto de entrada para depurar un caso concreto desde un
        notebook sin lanzar el experimento entero.
        """
        raise NotImplementedError

    def _fit_segmenters(self, dev_samples: list[Sample]) -> None:
        """Llama a `fit` en los segmentadores con `requires_fit = True`."""
        raise NotImplementedError

    def _build_components(self) -> tuple[list[Preprocessor], list[Segmenter]]:
        """Instancia preprocesadores y segmentadores NUEVOS desde la configuración.

        Se llama una vez por fold. No reutilizar instancias entre folds: un
        segmentador con `requires_fit` guarda los parámetros ajustados dentro
        del objeto, así que el fold siguiente arrancaría con información
        derivada del anterior sin que nada falle ni avise.
        """
        raise NotImplementedError

    @property
    def run_dir(self) -> Path:
        """Carpeta de salida de este run."""
        raise NotImplementedError
