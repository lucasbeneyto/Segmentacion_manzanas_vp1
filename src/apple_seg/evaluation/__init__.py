"""BLOQUE 3 — Evaluación.

Compara la máscara predicha con la máscara de referencia y produce números
comparables entre combinaciones (preprocesador x segmentador).

Clase padre del bloque: `Metric`. Función compartida: `confusion`, que cuenta
TP/FP/FN/TN una sola vez para que todas las métricas cuenten lo mismo.

Las métricas reales las añade el equipo en módulos nuevos de esta carpeta y se
usan importándolas directamente desde `main.py`. `EJEMPLO_metrica.py` es la
plantilla a copiar; no forma parte del sistema final.
"""

from apple_seg.evaluation.base import Metric, confusion

__all__ = ["Metric", "confusion"]
