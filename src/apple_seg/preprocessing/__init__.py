"""BLOQUE 1 — Preprocesado.

Transforma la imagen de entrada en otra imagen (mismo alto y ancho) más
favorable para la segmentación.

Clase padre del bloque: `Preprocessor`. Composición: `Chain` (es a su vez un
Preprocessor), que encadena N pasos. Ambas en `base.py`.

Preprocesadores, un fichero cada uno e independientes entre sí:

    gaussian                 FiltroGaussiano          PENDIENTE DE IMPLEMENTAR
    bilateral                FiltroBilateral          PENDIENTE DE IMPLEMENTAR
    clahe                    ClaheLuminancia          PENDIENTE DE IMPLEMENTAR
    chromatic_normalization  NormalizacionCromatica   PENDIENTE DE IMPLEMENTAR
    percentile_stretch       EstiramientoPercentiles  PENDIENTE DE IMPLEMENTAR
    luminance_opening        AperturaLuminancia       PENDIENTE DE IMPLEMENTAR
    dog_sharpening           RealceDoG                PENDIENTE DE IMPLEMENTAR

Las combinaciones se montan con `Chain` en los experimentos de `main.py`.
`EJEMPLO_preprocesador.py` es la plantilla a copiar; no forma parte del sistema.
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
