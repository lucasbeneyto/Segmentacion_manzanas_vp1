"""Pruebas de los segmentadores sobre imágenes sintéticas."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from apple_seg.core.registry import SEGMENTERS
from apple_seg.segmentation import Segmenter


@pytest.mark.parametrize("nombre", ["umbral_fijo", "otsu"])
@pytest.mark.parametrize("invertir", [False, True])
def test_color_segmenter_on_synthetic_apples(nombre, invertir):
    filas, columnas = np.ogrid[:25, :31]
    fruto = (filas - 12) ** 2 + (columnas - 15) ** 2 <= 6**2
    imagen = np.empty((25, 31, 3), dtype=np.uint8)
    imagen[:] = (0, 255, 0)  # Fondo verde en BGR.
    imagen[fruto] = (0, 0, 255)
    original = imagen.copy()

    segmentador: Segmenter = SEGMENTERS.create(nombre, invertir=invertir)
    prediccion = segmentador.predict(imagen)

    assert prediccion.dtype == np.bool_
    assert prediccion.shape == imagen.shape[:2]
    np.testing.assert_array_equal(prediccion, ~fruto if invertir else fruto)
    np.testing.assert_array_equal(imagen, original)


def test_otsu_recalcula_el_umbral_para_cada_imagen():
    segmentador = SEGMENTERS.create("otsu")
    esperado = np.zeros((4, 6), dtype=bool)
    esperado[:, 4:] = True

    # Reutilizar el umbral del fondo verde clasificaría el gris como fruto.
    for fondo in ((0, 255, 0), (128, 128, 128)):
        imagen = np.empty((4, 6, 3), dtype=np.uint8)
        imagen[:] = fondo
        imagen[esperado] = (0, 0, 255)
        np.testing.assert_array_equal(segmentador.predict(imagen), esperado)


@pytest.mark.parametrize("invertir", [False, True])
def test_umbral_fijo_en_el_limite(invertir):
    # En gris neutro, OpenCV codifica a* como 128.
    imagen = np.full((2, 3, 3), 127, dtype=np.uint8)
    segmentador = SEGMENTERS.create("umbral_fijo", umbral=128, invertir=invertir)

    np.testing.assert_array_equal(
        segmentador.predict(imagen), np.full((2, 3), invertir, dtype=bool)
    )


@pytest.mark.parametrize("umbral", [-1, 256, 127.5])
def test_umbral_fijo_rechaza_valores_fuera_de_la_escala(umbral):
    with pytest.raises(ValueError, match="entero entre 0 y 255"):
        SEGMENTERS.create("umbral_fijo", umbral=umbral)


def test_umbral_hsv_combina_rangos_y_filtra_por_saturacion_y_brillo():
    # Rojo en ambos extremos de H, amarillo, verde, rojizo apagado y rojo oscuro.
    hsv = np.array([[
        [0, 255, 255], [179, 255, 255], [30, 255, 255],
        [60, 255, 255], [0, 10, 255], [0, 255, 20],
    ]], dtype=np.uint8)
    imagen = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    original = imagen.copy()
    segmentador = SEGMENTERS.create(
        "umbral_hsv",
        rangos=[[[0, 90, 100], [35, 255, 255]], [[170, 90, 100], [179, 255, 255]]],
    )

    prediccion = segmentador.predict(imagen)
    assert prediccion.dtype == np.bool_
    np.testing.assert_array_equal(prediccion, [[True, True, True, False, False, False]])
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize("rangos", [
    [],
    [[[0, 90], [10, 255]]],
    [[[170, 90, 100], [10, 255, 255]]],
    [[[170, 90, 100], [180, 255, 255]]],
    [[[170, 90.5, 100], [179, 255, 255]]],
])
def test_umbral_hsv_rechaza_rangos_invalidos(rangos):
    with pytest.raises(ValueError):
        SEGMENTERS.create("umbral_hsv", rangos=rangos)
