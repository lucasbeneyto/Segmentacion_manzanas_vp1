"""Pruebas de la búsqueda con Optuna y del canal b* de los umbrales de Lab."""

import numpy as np
import optuna
import pytest

from apple_seg.optimizacion import cifras_criterio, reconstruir
from apple_seg.segmentation.segmenters.threshold import Otsu, UmbralFijo


def test_cifras_criterio_coincide_con_las_definiciones():
    # IoU medio = media de las medias por fold; F1 global con los recuentos acumulados.
    cifras = cifras_criterio([[0.2, 0.4], [0.6]], tp=6, fp=2, fn=4)
    assert cifras["iou"] == pytest.approx((0.3 + 0.6) / 2)
    assert cifras["object_f1"] == pytest.approx(12 / 18)
    iou, f1 = cifras["iou"], cifras["object_f1"]
    assert cifras["media_armonica"] == pytest.approx(2 * iou * f1 / (iou + f1))


def test_cifras_criterio_sin_objetos_ni_errores():
    assert cifras_criterio([[1.0]], tp=0, fp=0, fn=0)["object_f1"] == 1.0
    assert cifras_criterio([[0.0]], tp=0, fp=3, fn=0)["media_armonica"] == 0.0


def test_reconstruir_da_los_mismos_parametros():
    def construir(trial):
        umbral = trial.suggest_int("umbral", 90, 220)
        return None, UmbralFijo(umbral=umbral, canal=trial.suggest_categorical("canal", ["a", "b"]))

    estudio = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    estudio.optimize(lambda t: construir(t)[1].umbral, n_trials=3)
    _, segmentador = reconstruir(construir, estudio.best_trial)
    assert segmentador.umbral == estudio.best_trial.params["umbral"]
    assert segmentador.canal == estudio.best_trial.params["canal"]


@pytest.mark.parametrize("clase", [UmbralFijo, Otsu])
def test_canal_b_separa_amarillo_de_verde(clase):
    # Amarillo (b* = 206 en el Lab de OpenCV) frente a verde hoja (b* = 172), en BGR.
    imagen = np.zeros((6, 8, 3), dtype=np.uint8)
    imagen[:, :4] = (40, 210, 230)   # amarillo
    imagen[:, 4:] = (40, 140, 60)    # verde hoja
    segmentador = clase(canal="b", umbral=190) if clase is UmbralFijo else clase(canal="b")
    mascara = segmentador.predict(imagen)
    assert mascara.dtype == np.bool_
    assert mascara[:, :4].all() and not mascara[:, 4:].any()


def test_canal_no_valido():
    with pytest.raises(ValueError, match="canal"):
        UmbralFijo(canal="L")
