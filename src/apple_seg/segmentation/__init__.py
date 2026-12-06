"""BLOQUE 2 — Segmentación.

Convierte una imagen (ya preprocesada) en una máscara binaria donde True marca
los píxeles de manzana. Solo se emplean técnicas clásicas de visión por
computador, las estudiadas en la asignatura.

Organización:
    base.py      Clases padre comunes al bloque: `Segmenter` y `MaskRefiner`,
                 y `RefinerChain`, que encadena refinadores.
    segmenters/  Segmentadores: imagen -> máscara.
    refiners/    Refinadores de máscara (postprocesado): máscara -> máscara.

Lo nuevo se añade como módulo dentro de la subcarpeta que corresponda y se usa
importándolo desde `main.py`.
"""

from apple_seg.segmentation.base import MaskRefiner, RefinerChain, Segmenter

__all__ = ["Segmenter", "MaskRefiner", "RefinerChain"]
