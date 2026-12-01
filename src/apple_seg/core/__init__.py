"""Tipos de datos compartidos por todos los bloques.

Es el "idioma común" del sistema: qué es una imagen, qué es una máscara y qué
objetos viajan entre bloques. No contiene lógica de visión por computador.
"""

from apple_seg.core.types import Image, Mask, Prediction, Sample

__all__ = ["Image", "Mask", "Sample", "Prediction"]
