"""Prueba de integración del pipeline completo.

Ejecuta `pipeline.cross_validate` con un experimento mínimo (2 preprocesadores
x 2 segmentadores x 2 métricas) sobre un dataset sintético y comprueba que la
tabla de resultados tiene el número de filas esperado, las columnas de
`pipeline.COLUMNAS` y que se han escrito metrics.csv y params.json.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import pytest

import main as experimentos
from apple_seg import pipeline
from apple_seg.data.splits import save_folds
from apple_seg.evaluation.pixel_metrics import IoU, Precision
from apple_seg.preprocessing import Chain
from apple_seg.reporting import clasificaciones_cv, ordenar_media_armonica
from apple_seg.segmentation.segmenters import UmbralFijo


def test_cross_validate_produces_expected_rows(tmp_path, monkeypatch):
    imagenes, mascaras = tmp_path / "images", tmp_path / "masks"
    imagenes.mkdir()
    mascaras.mkdir()
    imagen = np.zeros((12, 12, 3), dtype=np.uint8)
    imagen[3:9, 3:9, 2] = 255
    pares = [["a", "b"], ["c", "d"]]
    for identificador in pares[0] + pares[1]:
        assert cv2.imwrite(str(imagenes / f"{identificador}.png"), imagen)
        assert cv2.imwrite(str(mascaras / f"{identificador}.png"), imagen[:, :, 2])
    folds = tmp_path / "folds.json"
    save_folds([{"train": pares[1 - i], "val": par} for i, par in enumerate(pares)], folds)
    resultados = tmp_path / "runs"
    monkeypatch.setattr(pipeline, "IMAGES_DIR", imagenes)
    monkeypatch.setattr(pipeline, "MASKS_DIR", mascaras)
    monkeypatch.setattr(pipeline, "FOLDS_PATH", folds)
    monkeypatch.setattr(pipeline, "RESULTS_DIR", resultados)

    preprocesadores = [Chain([], name=nombre) for nombre in ("baseline", "identidad")]
    segmentadores = [UmbralFijo(name="normal"), UmbralFijo(invertir=True, name="invertido")]
    componentes = (preprocesadores, segmentadores, [IoU(), Precision()])
    tabla = pipeline.cross_validate("prueba", *componentes)
    assert len(tabla) == 32
    assert list(tabla.columns) == list(pipeline.COLUMNAS)
    assert set(zip(tabla["fold"], tabla["sample_id"])) == {(0, "a"), (0, "b"), (1, "c"), (1, "d")}
    assert set(tabla["split"]) == {"val"}
    completa = resultados / "prueba"
    originales = {p.name: p.read_bytes() for p in completa.iterdir()}
    assert set(originales) == {"metrics.csv", "params.json"}

    limitada = pipeline.cross_validate("prueba", *componentes, limit=1)
    assert len(limitada) == 16
    carpeta_limitada = resultados / "prueba_limit_1"
    assert (carpeta_limitada / "metrics.csv").is_file()
    assert json.loads((carpeta_limitada / "params.json").read_text(encoding="utf-8"))["limit"] == 1
    assert {p.name: p.read_bytes() for p in completa.iterdir()} == originales
    for limite in (0, -1):
        with pytest.raises(ValueError, match="mayor que cero"):
            pipeline.cross_validate("prueba", *componentes, limit=limite)


def test_clasificacion_armonica_y_seleccion(tmp_path, monkeypatch):
    metricas = experimentos.metricas_por_defecto()
    validacion = {(0, "a"), (1, "b")}
    filas = []
    # Equilibrada y sesgada tienen la misma media aritmética (0.6).
    casos = {
        "equilibrada": (0.6, [(1, 0, 0), (2, 0, 4)]),
        "sesgada": (0.8, [(1, 0, 0), (0, 0, 3)]),
        "deteccion": (0.1, [(1, 0, 0), (1, 0, 0)]),
        "cero": (0.0, [(0, 0, 1), (0, 0, 1)]),
    }
    for nombre, (iou, recuentos) in casos.items():
        for (fold, imagen), (tp, fp, fn) in zip(sorted(validacion), recuentos):
            f1 = 2 * tp / (2 * tp + fp + fn)
            for metrica in metricas:
                filas.append({
                    "preprocessor_id": "baseline", "segmenter_id": nombre, "fold": fold,
                    "sample_id": imagen, "split": "val", "metric": metrica.id,
                    "value": iou if metrica.id == "iou" else f1,
                    "object_tp": tp, "object_fp": fp, "object_fn": fn,
                })
    tabla = pd.DataFrame(filas)
    combinaciones = {("baseline", nombre) for nombre in casos}
    orden = clasificaciones_cv(tabla, validacion, combinaciones, metricas)
    assert orden["iou"].index[0] == ("baseline", "sesgada")
    conjunta = orden["media_armonica"]
    assert conjunta.index[0] == ("baseline", "equilibrada")
    equilibrada = conjunta.loc[("baseline", "equilibrada")]
    assert equilibrada[("media_armonica", "valor")] == pytest.approx(0.6)
    assert equilibrada[("object_f1", "global")] == pytest.approx(0.6)
    assert equilibrada[("object_f1", "media")] == pytest.approx(0.75)
    assert equilibrada[("object_tp", "total")] == 3
    assert conjunta.loc[("baseline", "cero"), ("media_armonica", "valor")] == 0

    # A igual H, se prefiere el mayor mínimo; después, el identificador.
    empates = conjunta.drop(index=("baseline", "deteccion"))
    empates[("media_armonica", "valor")] = 0.5
    empates[("media_armonica", "minimo")] = [0.4, 0.5, 0.5]
    assert list(ordenar_media_armonica(empates).index.get_level_values("segmenter_id")) == [
        "cero", "sesgada", "equilibrada",
    ]

    etapas = ("etapa0", "etapa0_mean_shift")
    candidatos = (["sesgada", "cero"], ["equilibrada", "deteccion"])
    for etapa, nombres in zip(etapas, candidatos):
        carpeta = tmp_path / etapa
        carpeta.mkdir()
        tabla[tabla["segmenter_id"].isin(nombres)].to_csv(carpeta / "metrics.csv", index=False)
        parametros = {
            "fase": "cv", "limit": None, "errores": [],
            "metricas": [{"id": metrica.id} for metrica in metricas],
            "preprocesadores": [{"id": "baseline"}],
            "segmentadores": [{"id": nombre} for nombre in nombres],
        }
        (carpeta / "params.json").write_text(json.dumps(parametros), encoding="utf-8")
    monkeypatch.setattr(experimentos, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(experimentos, "_validacion_esperada", lambda: validacion)
    try:
        esperados = {"media_armonica": "equilibrada", "iou": "sesgada", "object_f1": "deteccion"}
        for criterio, ganador in esperados.items():
            monkeypatch.setattr(experimentos, "CRITERIO_SELECCION", criterio)
            assert experimentos._ranking(etapas, "segmenter_id")[0] == ganador
    finally:
        experimentos._ranking_con_criterio.cache_clear()
