"""BLOQUE 1 — Preprocesado.

Transforma la imagen de entrada en otra imagen (mismo alto y ancho) más
favorable para la segmentación.

Clase padre del bloque: `Preprocessor`.
Composición: `Chain` (es a su vez un Preprocessor, patrón composite), que
permite encadenar N pasos y tratar la cadena como un único componente.

Los preprocesadores reales los añade el equipo en módulos nuevos de esta
carpeta y se usan importándolos directamente desde `main.py`.
`EJEMPLO_preprocesador.py` es la plantilla a copiar; no forma parte del
sistema final.
"""

from apple_seg.preprocessing.base import Chain, Preprocessor

__all__ = ["Preprocessor", "Chain"]
