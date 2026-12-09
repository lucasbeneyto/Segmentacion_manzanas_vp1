"""Contrato del bloque de segmentación: las clases padre `Segmenter` y `MaskRefiner`.

`segment` recibe la imagen BGR `uint8` del preprocesador y la deja intacta.
Devuelve una máscara booleana del mismo alto y ancho, con `True` donde hay
manzana.

Si el método aprende un umbral de un histograma, unos centroides de color u
otros parámetros, lo hace en `fit`. En cada fold, el pipeline ajusta una
copia del segmentador con las imágenes de `train` ya preprocesadas. Si no
hay nada que ajustar, basta con el `fit` de la clase base.

Pasamos el refinado por separado como `refiner` (`MaskRefiner`). Así podemos
medir cuánto cambia el resultado al añadirlo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Sequence

from apple_seg.core.types import Image, Mask, Sample


def _id_por_defecto(obj: Any) -> str:
    """'Clase' o 'Clase(k=v,...)': id cuando no se ha dado un `name` explícito."""
    if not obj.params:
        return type(obj).__name__
    args = ",".join(f"{k}={v}" for k, v in sorted(obj.params.items()))
    return f"{type(obj).__name__}({args})"


class MaskRefiner(ABC):
    """Clase base de los refinadores de máscaras.

    Cada refinador implementa `apply` y devuelve una máscara booleana del
    mismo tamaño que la de entrada.

    Se pasa al segmentador como `refiner`. Para combinar varios pasos se
    puede usar `RefinerChain`.

    Args:
        name: Identificador para tablas. Si se omite, se genera a partir de la
            clase y sus parámetros.
        **params: Parámetros del refinador.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia)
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


class RefinerChain(MaskRefiner):
    """Secuencia de refinadores aplicada en orden; es a su vez un `MaskRefiner`.

    El segmentador recibe la cadena como un solo refinador. Cada paso recibe
    la máscara que devuelve el anterior.

        RefinerChain([CierreMascara(ksize=7), AperturaMascara(ksize=5),
                      FiltroArea(area_minima=200)], name="cierre_apertura_area")

    Args:
        steps: Refinadores a aplicar, en orden.
        name: Identificador de la cadena. Si se omite: los ids de los pasos
            unidos por "; ", o "sin_refinado" si la cadena está vacía.
    """

    def __init__(self, steps: Sequence[MaskRefiner] = (), name: str | None = None) -> None:
        super().__init__(name=name)
        self.steps = list(steps)

    def apply(self, mask: Mask) -> Mask:
        """Aplica los pasos en orden, comprobando el contrato después de cada uno."""
        for paso in self.steps:
            salida = paso(mask)
            if salida.dtype != bool or salida.shape != mask.shape:
                raise ValueError(
                    f"El paso '{paso.id}' de la cadena '{self.id}' rompe el contrato: "
                    f"recibe bool {mask.shape} y devuelve {salida.dtype} {salida.shape}."
                )
            mask = salida
        return mask

    def get_params(self) -> dict[str, Any]:
        """Parámetros de todos los pasos, en orden."""
        return {"steps": [{"id": paso.id, **paso.get_params()} for paso in self.steps]}

    @property
    def id(self) -> str:
        if self.name:
            return self.name
        if not self.steps:
            return "sin_refinado"
        return "; ".join(paso.id for paso in self.steps)

class Segmenter(ABC):
    """Clase base de los segmentadores.

    Cada método implementa `segment`. Si aprende algún parámetro de las
    imágenes de ajuste, también implementa `fit` y activa `requires_fit`.

    Args:
        refiner: Refinador de máscara opcional aplicado tras `segment`.
        name: Identificador para tablas y figuras. Si se omite, se genera a
            partir de la clase y sus parámetros, así que dos configuraciones del
            mismo método (umbral 150 y umbral 170) tienen ids distintos sin
            hacer nada. No puede contener '+'.
        **params: Parámetros del método; se vuelcan en el informe del experimento.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia)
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
        """Marca el segmentador como ajustado. La clase base no calcula parámetros."""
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
