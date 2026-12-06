"""Coincidencia perfecta y convenciones para máscaras sin fruta."""

from __future__ import annotations

import numpy as np
import pytest

from main import metricas_por_defecto
from apple_seg.evaluation.pixel_metrics import IoU


def test_iou_perfect_match():
    mascara = np.array([[True, False], [True, False]])
    assert IoU()(mascara, mascara) == 1


def test_metrics_on_empty_masks():
    vacia = np.zeros((2, 2), dtype=bool)
    fruta = vacia.copy()
    fruta[0, 0] = True
    for metrica in metricas_por_defecto():
        if metrica.id == "hausdorff":
            assert np.isnan(metrica(vacia, vacia))
            assert np.isnan(metrica(vacia, fruta))
            assert np.isnan(metrica(fruta, vacia))
            continue
        ambas = 0 if metrica.id in {"fpr", "count_error"} else 1
        una = {"accuracy": 0.75, "count_error": 1}.get(metrica.id, 0)
        assert metrica(vacia, vacia) == ambas
        assert metrica(vacia, fruta) == una
        assert metrica(fruta, vacia) == (0.25 if metrica.id == "fpr" else una)
    assert np.isnan(next(m for m in metricas_por_defecto() if m.id == "fpr")(vacia, ~vacia))
