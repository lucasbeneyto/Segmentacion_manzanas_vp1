"""apple_seg — Sistema de visión clásico para la segmentación de manzanas en árbol.

Paquete raíz del proyecto final de Visión por Computador I (curso 2026/2027).

La arquitectura se organiza en tres bloques principales e intercambiables, unidos
por el pipeline:

    data  ->  preprocessing  ->  segmentation  ->  evaluation  ->  reporting

Cada bloque expone una clase padre (contrato) y N implementaciones concretas. Un
experimento se define en `main.py` como listas de objetos (M preprocesadores,
N segmentadores, K métricas) y `pipeline.cross_validate` evalúa las M x N
combinaciones.

Clases padre del contrato:
    - data.ImageLoader
    - preprocessing.Preprocessor
    - segmentation.Segmenter (y MaskRefiner)
    - evaluation.Metric
"""

__version__ = "0.1.0"
