"""CLAHE sobre la luminancia: contraste local adaptativo.

ESTADO: PENDIENTE DE IMPLEMENTAR. Solo está la estructura; `apply` lanza
NotImplementedError.

Iguala el contraste entre zonas en sombra dura y zonas al sol sin cambiar
el tono, porque solo modifica la luminancia (L* de Lab o V de HSV).
Apenas afecta a Otsu sobre a*, que no usa la luminancia.
Riesgo: con clip_limit alto amplifica la textura de las hojas.
"""

from __future__ import annotations

from apple_seg.core.types import Image
from apple_seg.preprocessing.base import Preprocessor


class ClaheLuminancia(Preprocessor):
    """CLAHE sobre L* (Lab) o V (HSV), volviendo después a BGR.

    Args:
        clip_limit: Límite de contraste. Rango a barrer: 1.0 a 4.0.
        tile_grid: Teselas por lado. Rango a barrer: 4, 8, 16.
        espacio: "lab" (canal L*) o "hsv" (canal V).

    Implementación prevista: cv2.cvtColor a Lab o HSV, cv2.createCLAHE(clipLimit, (tile_grid, tile_grid)).apply
        sobre la luminancia y cv2.cvtColor de vuelta a BGR.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8, espacio: str = "lab", **kwargs) -> None:
        super().__init__(clip_limit=clip_limit, tile_grid=tile_grid, espacio=espacio, **kwargs)
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid
        self.espacio = espacio

    def apply(self, image: Image) -> Image:
        # TODO: PENDIENTE DE IMPLEMENTAR.
        raise NotImplementedError
