"""Pruebas de UmbralCromatico (canal cromático a medida de la sección 5b)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from apple_seg.core.types import Sample
from apple_seg.segmentation.segmenters.threshold_chromatic import UmbralCromatico


def _escena_amarilla():
    """Fondo verde con dos discos amarillos y su máscara exacta (BGR uint8)."""
    filas, columnas = np.ogrid[:40, :60]
    disco1 = (filas - 12) ** 2 + (columnas - 15) ** 2 <= 7**2
    disco2 = (filas - 28) ** 2 + (columnas - 44) ** 2 <= 7**2
    fruto = disco1 | disco2
    imagen = np.empty((40, 60, 3), dtype=np.uint8)
    imagen[:] = (0, 255, 0)          # fondo verde en BGR
    imagen[fruto] = (0, 255, 255)    # manzana amarilla (B=0, G=255, R=255)
    return imagen, fruto


@pytest.mark.parametrize("modo", ["amarillez_verde", "amarillez_rgb"])
def test_recupera_las_manzanas_amarillas(modo):
    imagen, fruto = _escena_amarilla()
    original = imagen.copy()
    muestra = Sample(sample_id="s0", image=imagen, gt_mask=fruto)

    segmentador = UmbralCromatico(modo=modo)
    assert segmentador.requires_fit
    segmentador.fit([muestra])
    prediccion = segmentador.predict(imagen)

    assert prediccion.dtype == np.bool_
    assert prediccion.shape == imagen.shape[:2]
    np.testing.assert_array_equal(prediccion, fruto)
    np.testing.assert_array_equal(imagen, original)   # no modifica la entrada
    assert segmentador.is_fitted


def test_fit_aprende_un_umbral_dentro_del_rango_de_la_senal():
    imagen, fruto = _escena_amarilla()
    segmentador = UmbralCromatico(modo="amarillez_rgb")
    senal = segmentador.senal(imagen)

    antes = segmentador.umbral_
    segmentador.fit([Sample(sample_id="s0", image=imagen, gt_mask=fruto)])

    assert segmentador.umbral_ != antes
    assert float(senal.min()) <= segmentador.umbral_ <= float(senal.max())


def test_fit_no_comparte_estado_entre_copias():
    imagen, fruto = _escena_amarilla()
    base = UmbralCromatico(modo="amarillez_verde", alpha=0.2)
    copia = copy.deepcopy(base)
    copia.fit([Sample(sample_id="s0", image=imagen, gt_mask=fruto)])

    assert base.umbral_ == 0.0       # el original no se toca (como en el pipeline)
    assert copia.is_fitted and not base.is_fitted


def test_alpha_penaliza_el_verdor_en_el_modo_verde():
    imagen, _ = _escena_amarilla()
    verde = imagen[0, 0]  # un píxel de fondo verde
    sin_penalizar = UmbralCromatico(modo="amarillez_verde", alpha=0.0).senal(imagen)[0, 0]
    penalizado = UmbralCromatico(modo="amarillez_verde", alpha=0.2).senal(imagen)[0, 0]

    assert list(verde) == [0, 255, 0]
    assert penalizado < sin_penalizar   # restar ExG baja la señal del verde


@pytest.mark.parametrize("modo", ["", "amarillez", "b", None])
def test_rechaza_modos_desconocidos(modo):
    with pytest.raises(ValueError, match="modo debe ser"):
        UmbralCromatico(modo=modo)


def test_rechaza_alpha_negativo():
    with pytest.raises(ValueError, match="alpha no puede ser negativo"):
        UmbralCromatico(alpha=-0.1)


def test_id_refleja_los_parametros():
    # Dos configuraciones distintas deben tener ids distintos sin dar `name`.
    uno = UmbralCromatico(modo="amarillez_verde", alpha=0.2)
    otro = UmbralCromatico(modo="amarillez_rgb", alpha=0.0)
    assert uno.id != otro.id
    assert "UmbralCromatico" in uno.id
