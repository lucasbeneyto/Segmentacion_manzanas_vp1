"""Pruebas del etiquetado de regiones por Mean Shift."""

import numpy as np
import pytest

from apple_seg.core.registry import SEGMENTERS
import apple_seg.segmentation  # noqa: F401


RANGOS_ROJO = [[[0, 130, 180], [10, 255, 255]], [[170, 130, 180], [179, 255, 255]]]


def test_mean_shift_extiende_la_mascara_a_una_region_de_color_similar():
    imagen = np.empty((24, 32, 3), dtype=np.uint8)
    imagen[:, :16] = (0, 220, 0)
    imagen[:, 16:24] = (0, 0, 175)
    imagen[:, 24:] = (0, 0, 190)
    original = imagen.copy()

    modelo = SEGMENTERS.create(
        "mean_shift_lab", rangos=RANGOS_ROJO, radio_espacial=3,
        radio_color=15, tolerancia_union=12, apoyo_minimo=0.3,
    )
    prediccion = modelo.predict(imagen)
    assert prediccion.shape == imagen.shape[:2]
    assert not prediccion[:, :16].any()
    # La pirámide puede alterar los píxeles de la esquina de la frontera.
    assert prediccion[2:-2, 16:].all()
    np.testing.assert_array_equal(imagen, original)
    assert prediccion.dtype == np.bool_


def test_mean_shift_no_une_regiones_de_mismo_color_sin_conexion():
    imagen = np.full((24, 32, 3), (0, 175, 0), dtype=np.uint8)
    imagen[:, :8] = (0, 0, 225)
    imagen[:, 24:] = (0, 0, 225)
    modelo = SEGMENTERS.create("mean_shift_lab", rangos=RANGOS_ROJO)

    etiquetas, apoyo = modelo.grupos_y_apoyo(imagen)
    izquierda, derecha, fondo = etiquetas[12, [3, 29, 16]]
    assert len({izquierda, derecha, fondo}) == 3
    np.testing.assert_array_equal(apoyo[[izquierda, derecha, fondo]], [1, 1, 0])


def test_mean_shift_sin_apoyo_hsv_devuelve_fondo():
    imagen = np.full((8, 10, 3), 127, dtype=np.uint8)
    modelo = SEGMENTERS.create("mean_shift_lab", rangos=RANGOS_ROJO)
    np.testing.assert_array_equal(modelo.predict(imagen), np.zeros(imagen.shape[:2], dtype=bool))


@pytest.mark.parametrize("params", [
    {"radio_espacial": 0},
    {"radio_color": float("inf")},
    {"tolerancia_union": -1},
    {"apoyo_minimo": 0},
])
def test_mean_shift_rechaza_parametros_invalidos(params):
    with pytest.raises(ValueError):
        SEGMENTERS.create("mean_shift_lab", rangos=RANGOS_ROJO, **params)
