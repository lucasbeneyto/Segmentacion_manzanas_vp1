"""Pruebas de crecimiento a partir de semillas HSV."""

import cv2
import numpy as np
import pytest

from apple_seg.core.registry import SEGMENTERS
from apple_seg.segmentation.region_growing import _alcanzables, _distancias_vecinos


RANGOS_ROJO = [[[0, 130, 180], [10, 255, 255]], [[170, 130, 180], [179, 255, 255]]]


def test_crecimiento_recorre_una_cadena_y_respeta_una_barrera():
    lab = np.zeros((1, 5, 3), dtype=np.uint8)
    lab[0, :, 0] = [10, 13, 16, 40, 43]
    semillas = np.array([[True, False, False, False, True]])
    horizontal, vertical = _distancias_vecinos(lab)

    prediccion = _alcanzables(semillas, horizontal, vertical, tolerancia=3)
    np.testing.assert_array_equal(prediccion, [[True, True, True, True, True]])

    semillas[0, 4] = False
    prediccion = _alcanzables(semillas, horizontal, vertical, tolerancia=3)
    np.testing.assert_array_equal(prediccion, [[True, True, True, False, False]])


def test_crecimiento_no_salta_en_diagonal():
    lab = np.array([[[0, 0, 0], [255, 0, 0]], [[255, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    semillas = np.array([[True, False], [False, False]])
    horizontal, vertical = _distancias_vecinos(lab)

    prediccion = _alcanzables(semillas, horizontal, vertical, tolerancia=2)
    np.testing.assert_array_equal(prediccion, semillas)


def test_crecimiento_extiende_hsv_a_un_vecino_parecido():
    imagen = np.array([[[0, 0, 190], [0, 0, 179], [0, 255, 0]]], dtype=np.uint8)
    original = imagen.copy()
    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB).astype(np.int32)
    tolerancia = float(np.ceil(np.linalg.norm(lab[0, 0] - lab[0, 1])))
    segmentador = SEGMENTERS.create("crecimiento_regiones", rangos=RANGOS_ROJO, tolerancia=tolerancia)

    prediccion = segmentador.predict(imagen)
    assert prediccion.dtype == np.bool_
    np.testing.assert_array_equal(prediccion, [[True, True, False]])
    np.testing.assert_array_equal(imagen, original)


def test_crecimiento_sin_semillas_devuelve_fondo():
    imagen = np.full((2, 3, 3), 127, dtype=np.uint8)
    segmentador = SEGMENTERS.create("crecimiento_regiones", rangos=RANGOS_ROJO)

    np.testing.assert_array_equal(segmentador.predict(imagen), np.zeros((2, 3), dtype=bool))


@pytest.mark.parametrize("tolerancia", [-1, float("inf"), float("nan")])
def test_crecimiento_rechaza_tolerancias_invalidas(tolerancia):
    with pytest.raises(ValueError, match="tolerancia"):
        SEGMENTERS.create("crecimiento_regiones", rangos=RANGOS_ROJO, tolerancia=tolerancia)
