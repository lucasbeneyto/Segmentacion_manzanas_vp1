"""BLOQUE 1 — Preprocesado.

Transforma la imagen de entrada en otra imagen (mismo alto y ancho) más
favorable para la segmentación.

Clase padre del bloque: `Preprocessor`. Composición: `Chain` (es a su vez un
Preprocessor), que encadena N pasos. Ambas en `base.py`.

Preprocesadores, un fichero cada uno e independientes entre sí:

    gaussian                 FiltroGaussiano
    bilateral                FiltroBilateral
    clahe                    ClaheLuminancia
    chromatic_normalization  NormalizacionCromatica
    percentile_stretch       EstiramientoPercentiles
    luminance_opening        AperturaLuminancia
    dog_sharpening           RealceDoG

Las combinaciones se montan con `Chain` dentro del espacio de búsqueda de
`main.py`, que las optimiza con Optuna.
"""

from apple_seg.preprocessing.base import Chain, Preprocessor
from apple_seg.preprocessing.bilateral import FiltroBilateral
from apple_seg.preprocessing.chromatic_normalization import NormalizacionCromatica
from apple_seg.preprocessing.clahe import ClaheLuminancia
from apple_seg.preprocessing.dog_sharpening import RealceDoG
from apple_seg.preprocessing.gaussian import FiltroGaussiano
from apple_seg.preprocessing.luminance_opening import AperturaLuminancia
from apple_seg.preprocessing.percentile_stretch import EstiramientoPercentiles

__all__ = [
    "Preprocessor",
    "Chain",
    "FiltroGaussiano",
    "FiltroBilateral",
    "ClaheLuminancia",
    "NormalizacionCromatica",
    "EstiramientoPercentiles",
    "AperturaLuminancia",
    "RealceDoG",
]
