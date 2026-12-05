"""Prueba de integración del pipeline completo.

Ejecuta `pipeline.cross_validate` con un experimento mínimo (2 preprocesadores
x 2 segmentadores x 2 métricas) sobre un dataset sintético y comprueba que la
tabla de resultados tiene el número de filas esperado, las columnas de
`pipeline.COLUMNAS` y que se han escrito metrics.csv y params.json.
"""

from __future__ import annotations


def test_cross_validate_produces_expected_rows(tmp_path):
    raise NotImplementedError
