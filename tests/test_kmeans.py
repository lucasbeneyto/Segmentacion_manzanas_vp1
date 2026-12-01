"""Pruebas de K-means en Lab con candidatos HSV."""

import numpy as np
import pytest

from apple_seg.core.registry import SEGMENTERS
import apple_seg.segmentation  # noqa: F401


RANGOS_ROJO = [[[0, 130, 180], [10, 255, 255]], [[170, 130, 180], [179, 255, 255]]]


@pytest.mark.parametrize("apoyo_minimo, detecta_fruto", [(0.4, True), (0.45, False)])
def test_kmeans_extiende_hsv_segun_el_apoyo_del_grupo(apoyo_minimo, detecta_fruto):
    imagen = np.empty((10, 10, 3), dtype=np.uint8)
    imagen[:, :5] = (0, 220, 0)
    imagen[:, 5:8] = (0, 0, 150)
    imagen[:, 8:] = (0, 0, 220)
    original = imagen.copy()
    esperado = np.zeros((10, 10), dtype=bool)
    esperado[:, 5:] = detecta_fruto

    segmentador = SEGMENTERS.create(
        "kmeans_lab", rangos=RANGOS_ROJO, k=2, apoyo_minimo=apoyo_minimo
    )
    prediccion = segmentador.predict(imagen)
    assert prediccion.dtype == np.bool_
    np.testing.assert_array_equal(prediccion, esperado)
    np.testing.assert_array_equal(imagen, original)


def test_kmeans_sin_candidatos_hsv_devuelve_fondo():
    imagen = np.full((2, 3, 3), 127, dtype=np.uint8)
    segmentador = SEGMENTERS.create("kmeans_lab", rangos=RANGOS_ROJO, k=8)

    np.testing.assert_array_equal(segmentador.predict(imagen), np.zeros((2, 3), dtype=bool))


def test_kmeans_predice_en_una_imagen_de_un_pixel():
    imagen = np.array([[[0, 0, 255]]], dtype=np.uint8)
    segmentador = SEGMENTERS.create("kmeans_lab", rangos=RANGOS_ROJO, k=8)

    np.testing.assert_array_equal(segmentador.predict(imagen), [[True]])


def test_kmeans_reproduce_la_prediccion_con_muestreo():
    imagen = np.random.default_rng(7).integers(0, 256, (40, 35, 3), dtype=np.uint8)
    segmentador = SEGMENTERS.create(
        "kmeans_lab", rangos=RANGOS_ROJO, max_muestras=50, semilla=17
    )

    grupos, apoyo = segmentador.grupos_y_apoyo(imagen)
    grupos_repetidos, apoyo_repetido = segmentador.grupos_y_apoyo(imagen)
    np.testing.assert_array_equal(grupos, grupos_repetidos)
    np.testing.assert_array_equal(apoyo, apoyo_repetido)
