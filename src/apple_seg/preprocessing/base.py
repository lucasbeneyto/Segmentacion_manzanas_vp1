"""Contrato del bloque de preprocesado: la clase padre `Preprocessor` y `Chain`.

Cada paso recibe y devuelve una imagen BGR `uint8` de forma `(H, W, 3)`,
con el mismo alto y ancho. Así podemos encadenar pasos y pasar el resultado
a cualquier segmentador. Si un filtro trabaja en HSV, Lab o gris, vuelve
a BGR antes de devolver la imagen.

Si se necesita recortar o redimensionar, hay que guardar el tamaño original
en los metadatos para poder recuperar la escala de la máscara antes de
evaluarla.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from apple_seg.core.types import Image


class Preprocessor(ABC):
    """Clase base de los preprocesadores.

    Cada preprocesador implementa `apply`. La clase base guarda sus parámetros
    y genera el id que se usa en las tablas de resultados.

    Args:
        name: Identificador para tablas y figuras. Si se omite, se genera a
            partir de la clase y sus parámetros, p. ej. "Clahe(clip=2.0)".
            No puede contener '+', que separa preprocesador y segmentador en
            el identificador de cada combinación.
        **params: Parámetros del método; se vuelcan en el informe del experimento.
    """

    # `name` puede fijarse en la clase (nombre por defecto de todas sus
    # instancias) o pasarse al constructor (solo esa instancia)
    name: str | None = None

    def __init__(self, name: str | None = None, **params: Any) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = params

    @abstractmethod
    def apply(self, image: Image) -> Image:
        """Devuelve una imagen BGR `uint8` con el mismo alto y ancho."""

    def __call__(self, image: Image) -> Image:
        """Aplica el preprocesador a la imagen."""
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

    El pipeline usa la cadena igual que un preprocesador suelto. Si no hay
    pasos, devuelve la imagen tal cual. Esa es la referencia para comparar
    cuánto aporta el preprocesado.

        Chain([], name="baseline")
        Chain([FiltroGaussiano(ksize=5), ClaheLuminancia(clip_limit=2.0)], name="gauss_clahe")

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

        Si un paso cambia la forma o el tipo de la imagen, lanza `ValueError`
        con su nombre. Así podemos localizar el problema antes de segmentar.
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
