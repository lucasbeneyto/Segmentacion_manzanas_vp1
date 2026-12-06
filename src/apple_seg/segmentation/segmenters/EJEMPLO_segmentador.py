"""EJEMPLO — plantilla de un segmentador. NO forma parte del sistema final.

Este fichero existe solo para enseñar cómo se implementa un `Segmenter`. La
técnica que aplica (umbral fijo sobre el canal rojo) es deliberadamente
trivial: no es una propuesta de método para el proyecto. La plantilla de un
refinador de máscara está en `refiners/EJEMPLO_refinador.py`.

Para crear un segmentador real:
    1. Copia este fichero en esta carpeta con el nombre de la familia de
       métodos (p. ej. `color_threshold.py`).
    2. Cambia el nombre de la clase.
    3. Implementa `segment` respetando el contrato (ver README, sección 4.3).
    4. Si el método necesita estimar parámetros a partir de imágenes,
       impleméntalo en `fit` y declara `requires_fit = True`.
    5. Impórtalo en `main.py` y añádelo a la lista de segmentadores de un
       experimento.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from apple_seg.core.types import Image, Mask, Sample
from apple_seg.segmentation.base import Segmenter


class EjemploSegmentador(Segmenter):
    """EJEMPLO: marca como manzana los píxeles con canal R por encima de un umbral.

    Ilustra los puntos del contrato que suelen fallar:
        - la imagen llega en BGR (el canal rojo es el índice 2, no el 0);
        - la salida es un array de dtype bool, NO uint8 ni {0, 255};
        - la máscara conserva el (H, W) de la entrada;
        - la imagen de entrada no se modifica;
        - el refinado morfológico no se hace aquí dentro, sino en `refiner`,
          que la clase padre aplica sola dentro de `predict`.

    Args:
        umbral: Valor mínimo del canal rojo para considerar un píxel manzana.
    """

    def __init__(self, umbral: int = 150, **kwargs) -> None:
        super().__init__(umbral=umbral, **kwargs)
        self.umbral = umbral

    def segment(self, image: Image) -> Mask:
        canal_rojo = image[:, :, 2]
        return canal_rojo > self.umbral


class EjemploSegmentadorConAjuste(Segmenter):
    """EJEMPLO: igual que el anterior, pero estimando el umbral a partir de datos.

    Muestra cómo se usa `fit` para los métodos que necesitan ajustar parámetros.
    El pipeline llama a `fit` sobre una copia nueva del segmentador en cada
    fold, con las muestras de `train` ya preprocesadas. Nunca con `test`.

    Args:
        percentil: Percentil del canal rojo de los píxeles de manzana de las
            muestras de ajuste que se toma como umbral.
    """

    requires_fit = True

    def __init__(self, percentil: float = 10.0, **kwargs) -> None:
        super().__init__(percentil=percentil, **kwargs)
        self.percentil = percentil
        self.umbral_: int = 150  # valor por defecto hasta que se llame a fit

    def fit(self, samples: Iterable[Sample]) -> "EjemploSegmentadorConAjuste":
        valores = [
            s.image[:, :, 2][s.gt_mask]
            for s in samples
            if s.gt_mask is not None and s.gt_mask.any()
        ]
        if valores:
            self.umbral_ = int(np.percentile(np.concatenate(valores), self.percentil))
        self.is_fitted = True
        return self

    def segment(self, image: Image) -> Mask:
        return image[:, :, 2] > self.umbral_

