"""Contrato del bloque de segmentación: las clases padre `Segmenter` y `MaskRefiner`.

REGLA DEL CONTRATO
    entrada : imagen BGR uint8 (H, W, 3) -- la que devuelve el preprocesador
    salida  : máscara bool (H, W), True = píxel de manzana

Puntos clave para quien implemente un segmentador nuevo:
    - `segment` NO debe modificar la imagen de entrada.
    - La máscara devuelta debe tener el mismo (H, W) que la imagen recibida.
    - Si el método necesita estimar parámetros a partir de datos (umbrales
      aprendidos de histogramas, centroides de color, ...), se hace en `fit`.
      El pipeline lo llama con las muestras de `train` YA PREPROCESADAS por el
      preprocesador de la combinación, sobre una copia nueva del segmentador
      en cada fold. Los métodos sin ajuste heredan la implementación vacía.
    - El refinado morfológico se declara aparte (`refiner`, un `MaskRefiner`)
      para poder medir cuánto aporta, en lugar de esconderlo dentro de cada
      método.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

from apple_seg.core.types import Image, Mask, Sample


def _id_por_defecto(obj: Any) -> str:
    """'Clase' o 'Clase(k=v,...)': id cuando no se ha dado un `name` explícito."""
    if not obj.params:
        return type(obj).__name__
    args = ",".join(f"{k}={v}" for k, v in sorted(obj.params.items()))
    return f"{type(obj).__name__}({args})"


class MaskRefiner(ABC):
    """CLASE PADRE del refinado de máscaras.

    Contrato: máscara bool (H, W) -> máscara bool (H, W), misma forma.
    Subclases: implementar únicamente `apply`.

    Se pasa al segmentador como `refiner`. Si hacen falta varios pasos de
    refinado, se escribe un refinador que los haga todos.

    Args:
        name: Identificador para tablas. Si se omite, se genera a partir de la
            clase y sus parámetros.
        **params: Parámetros del refinador.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia).
    name: str | None = None

    def __init__(self, name: str | None = None, **params: Any) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = params

    @abstractmethod
    def apply(self, mask: Mask) -> Mask:
        """Devuelve la máscara refinada, bool y con la misma forma que la entrada."""

    def __call__(self, mask: Mask) -> Mask:
        return self.apply(mask)

    def get_params(self) -> dict[str, Any]:
        """Parámetros del refinador (se vuelcan en el informe del experimento)."""
        return dict(self.params)

    @property
    def id(self) -> str:
        """Identificador legible usado en tablas y nombres de ficheros."""
        return self.name or _id_por_defecto(self)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.id}>"


class Segmenter(ABC):
    """CLASE PADRE del bloque de segmentación.

    Subclases: implementar `segment`; opcionalmente sobrescribir `fit` y
    declarar `requires_fit = True`.

    Args:
        refiner: Refinador de máscara opcional aplicado tras `segment`.
        name: Identificador para tablas y figuras. Si se omite, se genera a
            partir de la clase y sus parámetros, así que dos configuraciones del
            mismo método (umbral 150 y umbral 170) tienen ids distintos sin
            hacer nada. No puede contener '+'.
        **params: Parámetros del método; se vuelcan en el informe del experimento.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia).
    name: str | None = None
    requires_fit: bool = False

    def __init__(
        self, refiner: MaskRefiner | None = None, name: str | None = None, **params: Any
    ) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = params
        self.refiner = refiner
        self.is_fitted: bool = False

    @abstractmethod
    def segment(self, image: Image) -> Mask:
        """Devuelve la máscara binaria de manzanas para la imagen dada."""

    def fit(self, samples: Iterable[Sample]) -> "Segmenter":
        """Ajusta parámetros sobre muestras de entrenamiento. Por defecto, no-op."""
        self.is_fitted = True
        return self

    def predict(self, image: Image) -> Mask:
        """`segment` + refinado opcional. Es lo que invoca el pipeline."""
        mask = self.segment(image)
        if self.refiner is not None:
            mask = self.refiner(mask)
        return mask

    def __call__(self, image: Image) -> Mask:
        return self.predict(image)

    def get_params(self) -> dict[str, Any]:
        """Parámetros del método (se vuelcan en el informe del experimento)."""
        params = dict(self.params)
        if self.refiner is not None:
            params["refiner"] = {"id": self.refiner.id, **self.refiner.get_params()}
        return params

    @property
    def id(self) -> str:
        """Identificador legible usado en tablas y nombres de ficheros."""
        return self.name or _id_por_defecto(self)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.id}>"
