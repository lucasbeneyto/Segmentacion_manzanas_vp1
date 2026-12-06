"""Refinadores de máscara: máscara bool (H, W) -> máscara bool (H, W).

Todos heredan de `segmentation.base.MaskRefiner` y se pasan al segmentador con
`refiner=...`: `Segmenter.predict` los aplica después de `segment`. Van aparte
del segmentador para poder medir en las tablas cuánto aporta el refinado.

Aquí van la morfología, el filtrado por área o por forma, el relleno de huecos
y la separación de objetos en contacto. `EJEMPLO_refinador.py` es la
plantilla a copiar; no forma parte del sistema.
"""

__all__: list[str] = []
