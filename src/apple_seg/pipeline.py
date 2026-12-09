"""
Pipeline: une los tres bloques en un experimento reproducible.

Dos funciones públicas, una por fase de la metodología:

    cross_validate(...)  compara M preprocesadores x N segmentadores con
                         validación cruzada por bloques DENTRO de dev.
                         Sirve para ELEGIR. No toca test.
    final_test(...)      reajusta la combinación elegida sobre dev entero y la
                         mide UNA sola vez sobre test.

Separarlas es deliberado: hace imposible mirar test por accidente mientras se
comparan configuraciones.

Tabla larga (formato canónico de resultados), una fila por
(muestra, combinación, métrica):

    fold | split | sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

Cada ejecución escribe en results/runs/<nombre>/:
    metrics.csv   la tabla larga
    params.json   id y get_params() de cada componente, fecha y particiones usadas
Las tablas y figuras para la memoria las genera `reporting` a partir de metrics.csv.

Decisiones que el código debe respetar (ver docs/decisiones.md):
    - Las muestras se cargan a memoria UNA vez: ~280 MB para las 100 imágenes.
      El loader sigue siendo perezoso; es el pipeline el que materializa, y
      así el orden de los bucles no obliga a releer imágenes de disco.
    - El segmentador se copia (`copy.deepcopy`) antes de cada ajuste: `fit`
      guarda estado en el objeto, y reutilizarlo entre folds es fuga de datos.
    - El ajuste es POR COMBINACIÓN y sobre imágenes YA PREPROCESADAS: el
      segmentador debe aprender en el mismo espacio en el que luego segmenta.
    - Un fallo en una combinación se registra y no aborta el resto.

Los bloques no importan nada de aquí: la dependencia va pipeline -> bloques.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd

from apple_seg.core.types import Prediction, Sample
from apple_seg.data.dataset import AppleDataset
from apple_seg.data.loader import DiskImageLoader
from apple_seg.data.splits import CLAVE_DEV, CLAVE_TEST, CLAVE_TRAIN, CLAVE_VAL, load_folds, load_split
from apple_seg.evaluation.base import Metric
from apple_seg.evaluation.evaluator import Evaluator
from apple_seg.preprocessing.base import Preprocessor
from apple_seg.segmentation.base import Segmenter

# Ubicación de los datos y de las salidas.
IMAGES_DIR = Path("data/raw/images")
MASKS_DIR = Path("data/raw/masks")
IMAGE_GLOB = "*.png"
SPLIT_PATH = Path("configs/split.json")
FOLDS_PATH = Path("configs/folds.json")
RESULTS_DIR = Path("results/runs")

COLUMNAS = (
    "fold",
    "split",
    "sample_id",
    "preprocessor_id",
    "segmenter_id",
    "metric",
    "value",
    "runtime_s",
)


# ------------------------------------------------------------------- fases


def cross_validate(
    nombre: str,
    preprocesadores: Sequence[Preprocessor],
    segmentadores: Sequence[Segmenter],
    metricas: Sequence[Metric],
    *,
    limit: int | None = None,
    pares: Sequence[tuple[Preprocessor, Segmenter]] | None = None,
) -> pd.DataFrame:
    """Validación cruzada por bloques de las M x N combinaciones, dentro de dev.

    Algoritmo:
        muestras = cargar_muestras(ids de dev)
        para cada fold i de FOLDS_PATH:
            train, val = muestras del fold
            para cada (pre, seg) en el producto preprocesadores x segmentadores:
                ajustado = _ajustar(seg, pre, train)      # copia + fit
                para cada muestra de val:
                    pred = run_single(muestra, pre, ajustado, fold=i)
                    filas += _evaluar(pred, muestra, metricas, split="val")
        _guardar_resultados(nombre, filas, componentes)

    Args:
        nombre: Nombre del experimento; también la carpeta en results/runs/.
        preprocesadores: Debe incluir la cadena vacía (`Chain([], "baseline")`).
        segmentadores: Los que tengan `requires_fit` se ajustan en cada fold.
        metricas: Todas se calculan sobre todas las combinaciones.
        limit: Usa solo las N primeras muestras de cada partición. Para
            comprobar rápido que todo encaja; guarda en una carpeta con sufijo `_limit_N`.
        pares: Si se da, se evalúan exactamente estas parejas (preprocesador,
            segmentador) en vez del producto cartesiano. Lo usa la comparación
            final, donde cada candidato es una pareja concreta salida de Optuna.
            `preprocesadores` y `segmentadores` deben contener, sin repetir, los
            componentes que aparecen en las parejas (se guardan en params.json).

    Returns:
        Tabla larga con `split = "val"` en todas las filas.
    """
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit debe ser mayor que cero.")
        nombre = f"{nombre}_limit_{limit}"
    _comprobar_componentes(preprocesadores, segmentadores, metricas)
    folds = load_folds(FOLDS_PATH)

    # Ids de cada fold (recortados con `limit`) y carga única de todas las
    # muestras que se van a usar.
    particiones = []
    for fold in folds:
        train, val = fold[CLAVE_TRAIN], fold[CLAVE_VAL]
        if limit is not None:
            train, val = train[:limit], val[:limit]
        particiones.append((train, val))
    necesarias = sorted({sid for train, val in particiones for sid in train + val})
    print(f"[{nombre}] cargando {len(necesarias)} imágenes de dev...")
    muestras = {m.sample_id: m for m in cargar_muestras(necesarias)}

    if pares is None:
        combinaciones = list(itertools.product(preprocesadores, segmentadores))
    else:
        combinaciones = list(pares)
        ids_pre = {p.id for p in preprocesadores}
        ids_seg = {s.id for s in segmentadores}
        if any(p.id not in ids_pre or s.id not in ids_seg for p, s in combinaciones):
            raise ValueError("Cada pareja debe usar componentes de las listas de preprocesadores y segmentadores.")
    print(
        f"[{nombre}] {len(combinaciones)} combinaciones x {len(folds)} folds "
        f"x {len(metricas)} métricas"
    )

    filas: list[dict] = []
    errores: list[dict] = []
    for i, (ids_train, ids_val) in enumerate(particiones):
        train = [muestras[sid] for sid in ids_train]
        val = [muestras[sid] for sid in ids_val]
        for preprocesador, segmentador in combinaciones:
            combo = f"{preprocesador.id}+{segmentador.id}"
            inicio = time.perf_counter()
            try:
                ajustado = _ajustar(segmentador, preprocesador, train)
                for muestra in val:
                    prediccion = run_single(muestra, preprocesador, ajustado, fold=i)
                    filas += _evaluar(prediccion, muestra, metricas, split="val")
            except Exception as error:  # aislamiento: una combinación rota no para el resto
                errores.append(
                    {"fold": i, "combinacion": combo, "error": repr(error),
                     "traceback": traceback.format_exc()}
                )
                print(f"  fold {i}  {combo:45s} ERROR: {error!r}")
                continue
            print(f"  fold {i}  {combo:45s} {len(val)} imágenes en {time.perf_counter() - inicio:.1f} s")

    if not filas:
        detalle = errores[0]["traceback"] if errores else "no se ha evaluado ninguna muestra"
        raise RuntimeError(f"Todas las combinaciones han fallado. Primer error:\n{detalle}")

    tabla = _a_tabla(filas)
    tabla.attrs["errores"] = errores
    carpeta = _guardar_resultados(
        nombre, tabla, preprocesadores, segmentadores, metricas,
        errores=errores, limit=limit, fase="cv",
        combinaciones=[[p.id, s.id] for p, s in combinaciones],
    )
    resumen = f"[{nombre}] {len(tabla)} filas en {carpeta / 'metrics.csv'}"
    if errores:
        resumen += f"  ({len(errores)} combinaciones fallidas: ver params.json)"
    print(resumen)
    return tabla


def final_test(
    nombre: str,
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    metricas: Sequence[Metric],
) -> pd.DataFrame:
    """Medida final de la combinación elegida en `cross_validate`.

    Ajusta sobre dev ENTERO (train + val de todos los folds) y evalúa una
    única vez sobre test. Las filas salen con `fold = None` y `split = "test"`.

    Se llama una vez, al final del proyecto, con la configuración ya cerrada.
    Volver a elegir configuración después de mirar este resultado lo invalida.
    """
    _comprobar_componentes([preprocesador], [segmentador], metricas)
    split = load_split(SPLIT_PATH)
    print(f"[{nombre}] cargando {len(split[CLAVE_DEV])} imágenes de dev y {len(split[CLAVE_TEST])} de test...")
    dev = cargar_muestras(split[CLAVE_DEV])
    test = cargar_muestras(split[CLAVE_TEST])

    inicio = time.perf_counter()
    ajustado = _ajustar(segmentador, preprocesador, dev)
    filas: list[dict] = []
    for muestra in test:
        prediccion = run_single(muestra, preprocesador, ajustado, fold=None)
        filas += _evaluar(prediccion, muestra, metricas, split="test")
    tabla = _a_tabla(filas)
    carpeta = _guardar_resultados(
        nombre, tabla, [preprocesador], [segmentador], metricas, fase="test", limit=None,
    )
    print(f"[{nombre}] {len(test)} imágenes de test en {time.perf_counter() - inicio:.1f} s · "
          f"{len(tabla)} filas en {carpeta / 'metrics.csv'}")
    return tabla


def final_test_externo(
    nombre: str,
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    metricas: Sequence[Metric],
    images_dir: str | Path,
    masks_dir: str | Path,
) -> pd.DataFrame:
    """Medida de la combinación elegida sobre un conjunto de test EXTERNO.

    Reajusta la configuración sobre el `dev` original (igual que `final_test`,
    para que los umbrales se aprendan exactamente como en el resto del proyecto)
    y evalúa una única vez sobre TODAS las imágenes del conjunto externo que se
    indique. Las filas salen con `fold = None` y `split = "test"`.

    El análisis y la discusión del proyecto se hacen sobre la partición 80/20
    interna; esta función solo produce la evaluación adicional que se reporta en
    el apéndice de la memoria.
    """
    _comprobar_componentes([preprocesador], [segmentador], metricas)
    split = load_split(SPLIT_PATH)
    externas = cargar_muestras(images_dir=images_dir, masks_dir=masks_dir)
    print(f"[{nombre}] reajustando sobre {len(split[CLAVE_DEV])} imágenes de dev y evaluando "
          f"sobre {len(externas)} imágenes de test externo...")
    dev = cargar_muestras(split[CLAVE_DEV])

    inicio = time.perf_counter()
    ajustado = _ajustar(segmentador, preprocesador, dev)
    filas: list[dict] = []
    for muestra in externas:
        prediccion = run_single(muestra, preprocesador, ajustado, fold=None)
        filas += _evaluar(prediccion, muestra, metricas, split="test")
    tabla = _a_tabla(filas)
    carpeta = _guardar_resultados(
        nombre, tabla, [preprocesador], [segmentador], metricas, fase="test_externo", limit=None,
        test_externo={"imagenes": str(images_dir), "mascaras": str(masks_dir)},
    )
    print(f"[{nombre}] {len(externas)} imágenes de test externo en "
          f"{time.perf_counter() - inicio:.1f} s · {len(tabla)} filas en {carpeta / 'metrics.csv'}")
    return tabla


# ------------------------------------------------------- piezas reutilizables
# Públicas porque son útiles para depurar un caso concreto desde un notebook.


def cargar_muestras(
    sample_ids: Sequence[str] | None = None,
    limit: int | None = None,
    images_dir: str | Path = IMAGES_DIR,
    masks_dir: str | Path = MASKS_DIR,
) -> list[Sample]:
    """Carga a memoria las muestras indicadas (todas si `sample_ids` es None).

    Construye un `DiskImageLoader` con `images_dir`, `masks_dir` e IMAGE_GLOB, y
    materializa la vista con `list(...)`. Por defecto usa el dataset interno
    (IMAGES_DIR/MASKS_DIR); se puede apuntar a otro conjunto (p. ej. un test
    externo) pasando otras carpetas.
    """
    dataset = AppleDataset(DiskImageLoader(images_dir, masks_dir, image_glob=IMAGE_GLOB))
    if sample_ids is not None:
        dataset = dataset.subset_by_ids(sample_ids)
    if limit is not None:
        dataset = dataset.subset(range(min(limit, len(dataset))))
    return list(dataset)


def run_single(
    muestra: Sample,
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    fold: int | None = None,
) -> Prediction:
    """Aplica una combinación a una muestra y mide el tiempo de cómputo.

    imagen -> preprocesador -> segmentador.predict -> Prediction, con
    `runtime_s` = preprocesado + segmentación.
    """
    inicio = time.perf_counter()
    imagen = preprocesador(muestra.image)
    mascara = segmentador.predict(imagen)
    duracion = time.perf_counter() - inicio

    # Contrato del segmentador: bool y mismo (H, W). Se comprueba aquí para que
    # el error nombre al culpable en vez de saltar dentro de una métrica.
    if mascara.dtype != bool or mascara.shape != muestra.image.shape[:2]:
        raise ValueError(
            f"'{segmentador.id}' devuelve {mascara.shape} {mascara.dtype}; el contrato "
            f"exige bool {muestra.image.shape[:2]}."
        )
    return Prediction(
        sample_id=muestra.sample_id,
        pred_mask=mascara,
        preprocessor_id=preprocesador.id,
        segmenter_id=segmentador.id,
        runtime_s=duracion,
        fold=fold,
    )


# ---------------------------------------------------------------- internas


def _preprocesar(muestra: Sample, preprocesador: Preprocessor) -> Sample:
    """Copia de la muestra con la imagen preprocesada (`dataclasses.replace`)."""
    return dataclasses.replace(muestra, image=preprocesador(muestra.image))


def _ajustar(
    segmentador: Segmenter, preprocesador: Preprocessor, muestras: Sequence[Sample]
) -> Segmenter:
    """Copia limpia del segmentador, ajustada sobre las muestras preprocesadas.

    Devuelve siempre una COPIA (`copy.deepcopy`), también si el segmentador no
    requiere ajuste: el original que viene de `main.py` no se toca nunca.
    """
    copia = copy.deepcopy(segmentador)
    if copia.requires_fit:
        copia.fit([_preprocesar(muestra, preprocesador) for muestra in muestras])
    return copia


def _evaluar(
    prediccion: Prediction, muestra: Sample, metricas: Sequence[Metric], split: str
) -> list[dict]:
    """Una fila de la tabla larga por métrica, con las columnas de COLUMNAS.

    Delega en `evaluation.Evaluator.evaluate_one`, que calcula las métricas y,
    para las métricas por objetos, añade los recuentos object_tp/fp/fn que
    `Evaluator.summarize` necesita para el valor global. Aquí solo se añaden
    las columnas `fold` (de `prediccion.fold`) y `split`.
    """
    filas = Evaluator(list(metricas)).evaluate_one(prediccion, muestra)
    for fila in filas:
        fila["fold"] = prediccion.fold
        fila["split"] = split
    return filas


def _guardar_resultados(
    nombre: str,
    tabla: pd.DataFrame,
    preprocesadores: Sequence[Preprocessor],
    segmentadores: Sequence[Segmenter],
    metricas: Sequence[Metric],
    *,
    errores: Sequence[dict] = (),
    **extra,
) -> Path:
    """Escribe metrics.csv y params.json en RESULTS_DIR / nombre. Devuelve la carpeta.

    Si la carpeta ya existe, sus ficheros se sobrescriben: relanzar un
    experimento con el mismo nombre sustituye sus resultados.
    """
    carpeta = RESULTS_DIR / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(carpeta / "metrics.csv", index=False)

    def describir(componentes):
        return [
            {"id": c.id, "clase": type(c).__name__, "params": c.get_params()}
            for c in componentes
        ]

    params = {
        "nombre": nombre,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "particion": {"split": str(SPLIT_PATH), "folds": str(FOLDS_PATH)},
        **extra,
        "preprocesadores": describir(preprocesadores),
        "segmentadores": describir(segmentadores),
        "metricas": describir(metricas),
        "errores": list(errores),
    }
    with open(carpeta / "params.json", "w", encoding="utf-8") as fichero:
        # default=str: algunos parámetros son tuplas anidadas o tipos de numpy.
        json.dump(params, fichero, indent=2, ensure_ascii=False, default=str)
    return carpeta


def _a_tabla(filas: list[dict]) -> pd.DataFrame:
    """Tabla larga con las columnas de COLUMNAS primero y las extra detrás.

    Las extra son los recuentos object_tp/fp/fn que el Evaluator añade a las
    métricas por objetos.
    """
    tabla = pd.DataFrame(filas)
    extra = [c for c in tabla.columns if c not in COLUMNAS]
    return tabla[list(COLUMNAS) + extra]


def _comprobar_componentes(
    preprocesadores: Sequence[Preprocessor],
    segmentadores: Sequence[Segmenter],
    metricas: Sequence[Metric],
) -> None:
    """Ids únicos y sin '+': si no, las filas de dos componentes se mezclarían."""
    for tipo, componentes in (
        ("preprocesadores", preprocesadores),
        ("segmentadores", segmentadores),
        ("metricas", metricas),
    ):
        if not componentes:
            raise ValueError(f"La lista de {tipo} está vacía.")
        ids = [c.id for c in componentes]
        repetidos = sorted({i for i in ids if ids.count(i) > 1})
        if repetidos:
            raise ValueError(f"Ids repetidos en {tipo}: {repetidos}. Dales un `name` distinto.")
        con_mas = [i for i in ids if "+" in i]
        if con_mas:
            raise ValueError(f"Los ids no pueden contener '+' ({tipo}: {con_mas}).")
