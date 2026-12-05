"""Contrato del bloque de preprocesado: la clase padre `Preprocessor` y `Chain`.

REGLA DEL CONTRATO
    entrada : imagen BGR uint8 (H, W, 3)
    salida  : imagen BGR uint8 (H, W, 3) con el MISMO alto y ancho

Mantener forma y tipo es lo que hace que cualquier preprocesador se pueda
encadenar con cualquier otro y conectar con cualquier segmentador. Un paso que
necesite trabajar en otro espacio de color (HSV, Lab, gris) debe convertir de
vuelta a BGR antes de devolver el resultado. Si un paso necesita redimensionar o
recortar, debe dejar el tamaño original en los metadatos de la muestra para que el
pipeline revierta la máscara antes de evaluarla.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from apple_seg.core.types import Image


class Preprocessor(ABC):
    """CLASE PADRE del bloque de preprocesado.

    Subclases: implementar únicamente `apply`. El resto (identificación,
    parámetros, trazabilidad) lo resuelve la clase base.

    Args:
        name: Identificador para tablas y figuras. Si se omite, se genera a
            partir de la clase y sus parámetros, p. ej. "Clahe(clip=2.0)".
            No puede contener '+', que separa preprocesador y segmentador en
            el identificador de cada combinación.
        **params: Parámetros del método; se vuelcan en el informe del experimento.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia).
    name: str | None = None

    def __init__(self, name: str | None = None, **params: Any) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = params

    @abstractmethod
    def apply(self, image: Image) -> Image:
        """Transforma la imagen. DEBE devolver BGR uint8 con el mismo (H, W)."""

    def __call__(self, image: Image) -> Image:
        """Azúcar sintáctico: `preproc(img)` equivale a `preproc.apply(img)`."""
        return self.apply(image)

    def get_params(self) -> dict[str, Any]:
        """Parámetros del componente (se vuelcan en el informe del experimento)."""
        return dict(self.params)

    @property
    def id(self) -> str:
        """Identificador legible usado en tablas y nombres de ficheros."""
        if self.name:
            return self.name
        if not self.params:
            return type(self).__name__
        args = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{type(self).__name__}({args})"

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.id}>"


class Chain(Preprocessor):
    """Secuencia de preprocesadores aplicada en orden; es a su vez un `Preprocessor`.

    Así el pipeline no distingue entre "un paso" y "una cadena de pasos". La
    cadena vacía devuelve la imagen tal cual y es el BASELINE obligatorio de
    todo experimento: sin él no se puede cuantificar cuánto aporta cada
    preprocesado.

        Chain([], name="baseline")
        Chain([Mediana(k=5), Clahe(clip=2.0)], name="mediana_clahe")

    Args:
        steps: Preprocesadores a aplicar, en orden.
        name: Identificador de la cadena. Si se omite: "baseline" para la
            cadena vacía, o los ids de los pasos unidos por "; ".
    """

    def __init__(self, steps: Sequence[Preprocessor] = (), name: str | None = None) -> None:
        super().__init__(name=name)
        self.steps = list(steps)

    def apply(self, image: Image) -> Image:
        """Aplica los pasos en orden. La cadena vacía devuelve la imagen tal cual.

        Comprueba el contrato después de cada paso: si uno cambia la forma o el
        tipo, el error dice cuál ha sido, en vez de fallar más adelante en el
        segmentador con un mensaje que no apunta a la causa.
        """
        for paso in self.steps:
            salida = paso(image)
            if salida.shape != image.shape or salida.dtype != image.dtype:
                raise ValueError(
                    f"El paso '{paso.id}' de la cadena '{self.id}' rompe el contrato: "
                    f"recibe {image.shape} {image.dtype} y devuelve {salida.shape} {salida.dtype}."
                )
            image = salida
        return image

    def get_params(self) -> dict[str, Any]:
        """Parámetros de todos los pasos, en orden."""
        return {"steps": [{"id": paso.id, **paso.get_params()} for paso in self.steps]}

    @property
    def id(self) -> str:
        if self.name:
            return self.name
        if not self.steps:
            return "baseline"
        return "; ".join(paso.id for paso in self.steps)
