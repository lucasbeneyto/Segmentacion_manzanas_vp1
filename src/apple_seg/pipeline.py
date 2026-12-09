"""Ejecución de los experimentos de segmentación.

Con `cross_validate` probamos las combinaciones de preprocesado y segmentación
en los folds por bloques de `dev`. Cuando ya hemos elegido una configuración,
`final_test` la ajusta con todo `dev` y la mide una vez en `test`. Dejamos esos
pasos separados para no consultar `test` al comparar configuraciones.

El cargador abre las imágenes a medida que se le piden. Aquí las guardamos en
memoria para que los bucles de los folds y las combinaciones no las vuelvan a
leer de disco. Las 100 imágenes ocupan unos 280 MB.

Antes de cada ajuste hacemos una copia del segmentador con `copy.deepcopy`.
Así el estado que guarda `fit` no pasa de un fold a otro. Ajustamos cada
combinación con imágenes ya preprocesadas, tal como las verá el segmentador
al predecir. En validación, si falla una combinación guardamos el error y
seguimos con las demás.

Cada ejecución deja `metrics.csv` y `params.json` en `results/runs/<nombre>/`.
En el CSV va una fila por muestra, combinación y métrica:

    fold | split | sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s

En el JSON quedan los ids, los parámetros de `get_params()`, la fecha y las
particiones usadas. `reporting` parte del CSV para generar tablas y figuras.

El pipeline importa los bloques de datos, preprocesado, segmentación y
evaluación. Esos bloques funcionan sin importar el pipeline. Hay más detalles
en `docs/decisiones.md`.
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

# Ubicacion de los datos y de las salidas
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
    """Compara configuraciones con los folds de `dev`.

    Cargamos las imágenes una vez. En cada fold se ajusta una copia del
    segmentador con `train` y se guardan las métricas de las imágenes de `val`.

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
    # Salida separada para las ejecuciones de prueba
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit debe ser mayor que cero.")
        nombre = f"{nombre}_limit_{limit}"
    _comprobar_componentes(preprocesadores, segmentadores, metricas)
    folds = load_folds(FOLDS_PATH)

    # Recorte de train y val por fold, si se indicó un límite
    particiones = []
    for fold in folds:
        train, val = fold[CLAVE_TRAIN], fold[CLAVE_VAL]
        if limit is not None:
            train, val = train[:limit], val[:limit]
        particiones.append((train, val))
    # Una sola carga por imagen, aunque aparezca en varios folds
    necesarias = sorted({sid for train, val in particiones for sid in train + val})
    print(f"[{nombre}] cargando {len(necesarias)} imágenes de dev...")
    muestras = {m.sample_id: m for m in cargar_muestras(necesarias)}

    # Cuadricula completa o solo las parejas candidatas de Optuna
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

    # Acumulacion de resultados y errores por fold y combinacion
    filas: list[dict] = []
    errores: list[dict] = []
    for i, (ids_train, ids_val) in enumerate(particiones):
        train = [muestras[sid] for sid in ids_train]
        val = [muestras[sid] for sid in ids_val]
        for preprocesador, segmentador in combinaciones:
            combo = f"{preprocesador.id}+{segmentador.id}"
            inicio = time.perf_counter()
            try:
                # Se ajusta una copia para no arrastrar el estado de un fold a otro
                ajustado = _ajustar(segmentador, preprocesador, train)
                for muestra in val:
                    prediccion = run_single(muestra, preprocesador, ajustado, fold=i)
                    filas += _evaluar(prediccion, muestra, metricas, split="val")
            except Exception as error:  # Si falla una combinacion, las demás siguen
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

    # Tabla larga y registro de las combinaciones que han fallado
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
    """Evalúa en `test` la configuración elegida en validación cruzada.

    El ajuste usa todo `dev`. En la tabla devuelta, `fold` es `None` y
    `split` es `"test"`.

    Usamos esta medida una vez al final. No sirve para elegir otra configuración.
    """
    _comprobar_componentes([preprocesador], [segmentador], metricas)
    split = load_split(SPLIT_PATH)
    print(f"[{nombre}] cargando {len(split[CLAVE_DEV])} imágenes de dev y {len(split[CLAVE_TEST])} de test...")
    dev = cargar_muestras(split[CLAVE_DEV])
    test = cargar_muestras(split[CLAVE_TEST])

    # Ajuste con dev completo; las imágenes de test solo se usan para medir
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
# Son públicas para poder depurar un caso concreto desde un notebook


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
    # Seleccion por identificador antes de leer las imágenes de disco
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
    """Preprocesa la imagen, predice la máscara y devuelve una `Prediction`.

    `runtime_s` incluye el preprocesado y la predicción. Si la máscara no es
    booleana o tiene otro tamaño que la imagen, lanza `ValueError`.
    """
    inicio = time.perf_counter()
    imagen = preprocesador(muestra.image)
    mascara = segmentador.predict(imagen)
    duracion = time.perf_counter() - inicio

    # Comprobacion de la máscara: booleana y del mismo tamaño que la imagen
    # El error indica qué segmentador falló antes de calcular las métricas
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
    """Devuelve una copia del segmentador.

    Si el método necesita ajuste, lo hacemos en la copia y con las imágenes
    ya preprocesadas. Así cada fold empieza con el mismo segmentador original.
    """
    copia = copy.deepcopy(segmentador)
    if copia.requires_fit:
        # Ajuste en el mismo espacio preprocesado que se usará al segmentar
        copia.fit([_preprocesar(muestra, preprocesador) for muestra in muestras])
    return copia


def _evaluar(
    prediccion: Prediction, muestra: Sample, metricas: Sequence[Metric], split: str
) -> list[dict]:
    """Devuelve las filas de métricas de una predicción con su `fold` y `split`.

    El evaluador también guarda los TP, FP y FN de objetos que usa después
    `Evaluator.summarize` para calcular las métricas globales.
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

    # Configuracion de la ejecucion junto al CSV para poder identificar sus resultados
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
        # default=str permite serializar tipos que JSON no reconoce, como los de NumPy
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
