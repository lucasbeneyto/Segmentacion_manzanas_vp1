"""Pruebas de Watershed sobre máscaras candidatas sintéticas."""

import cv2
import numpy as np
import pytest

from apple_seg.core.registry import SEGMENTERS
import apple_seg.segmentation  # noqa: F401


RANGOS_ROJO = [[[0, 130, 180], [10, 255, 255]], [[170, 130, 180], [179, 255, 255]]]


def test_watershed_separa_dos_frutos_que_hsv_une():
    imagen = np.zeros((72, 90, 3), dtype=np.uint8)
    cv2.circle(imagen, (27, 35), 18, (0, 0, 220), -1)
    cv2.circle(imagen, (61, 35), 18, (0, 0, 235), -1)
    original = imagen.copy()
    segmentador = SEGMENTERS.create("watershed_hsv", rangos=RANGOS_ROJO)
    candidata = segmentador.umbral_hsv.predict(imagen)
    total, _ = cv2.connectedComponents(candidata.astype(np.uint8))
    assert total == 2  # Fondo y un solo componente HSV.

    etiquetas = segmentador.segment_instances(imagen)
    prediccion = segmentador.predict(imagen)
    assert etiquetas.dtype == np.int32
    assert etiquetas[35, 27] > 0 and etiquetas[35, 61] > 0
    assert etiquetas[35, 27] != etiquetas[35, 61]
    assert prediccion.dtype == np.bool_
    np.testing.assert_array_equal(prediccion, etiquetas > 0)
    assert not (prediccion & ~candidata).any()
    np.testing.assert_array_equal(imagen, original)


def test_watershed_conserva_marcador_de_un_fruto_pequeno_junto_al_borde():
    imagen = np.zeros((68, 80, 3), dtype=np.uint8)
    cv2.circle(imagen, (30, 34), 19, (0, 0, 225), -1)
    cv2.circle(imagen, (1, 3), 2, (0, 0, 225), -1)
    segmentador = SEGMENTERS.create("watershed_hsv", rangos=RANGOS_ROJO, fraccion_distancia=0.85)

    etiquetas = segmentador.segment_instances(imagen)
    assert etiquetas[3, 1] > 0 and etiquetas[34, 30] > 0
    assert etiquetas[3, 1] != etiquetas[34, 30]


def test_watershed_sin_candidatos_devuelve_fondo():
    imagen = np.full((3, 4, 3), 127, dtype=np.uint8)
    segmentador = SEGMENTERS.create("watershed_hsv", rangos=RANGOS_ROJO)

    np.testing.assert_array_equal(segmentador.predict(imagen), np.zeros((3, 4), dtype=bool))


@pytest.mark.parametrize("fraccion", [0, -0.5, 1.1, float("nan")])
def test_watershed_rechaza_fracciones_invalidas(fraccion):
    with pytest.raises(ValueError, match="fracción"):
        SEGMENTERS.create("watershed_hsv", rangos=RANGOS_ROJO, fraccion_distancia=fraccion)
