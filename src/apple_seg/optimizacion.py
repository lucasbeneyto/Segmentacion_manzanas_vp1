"""Búsqueda de hiperparámetros con Optuna.

Sustituye a las rejillas fijas: en vez de probar una lista cerrada de valores,
Optuna (muestreador TPE) propone configuraciones y aprende de los resultados
anteriores qué zonas del espacio merecen más intentos.

Piezas:
    cargar_particiones  carga UNA vez las imágenes de dev, repartidas en los folds
                        de configs/folds.json (las 20 de test no se tocan nunca).
    evaluar             evalúa una configuración con validación cruzada y devuelve
                        las tres cifras del criterio del proyecto: IoU medio entre
                        folds, F1 de objetos global y su media armónica.
    optimizar           crea o reanuda un estudio y lanza los intentos.
    mejores_intentos    los mejores intentos completados de un estudio.
    reconstruir         vuelve a construir los componentes de un intento.

Qué se busca (los espacios de búsqueda) se define en `main.py`; aquí solo está
cómo se busca.

Decisiones (ver docs/decisiones.md):
    - Durante la búsqueda solo se calculan las métricas del criterio, no las 11:
      triplicarían el tiempo. Los mejores intentos se reevalúan después con
      `pipeline.cross_validate` y todas las métricas.
    - Las definiciones coinciden con las de `reporting.clasificaciones_cv`: IoU
      medio = media de las medias por fold; F1 de objetos global = TP, FP y FN
      acumulados con `confusion_objetos`, la misma función que usa `ObjectF1`.
    - Poda: tras cada fold se informa del criterio parcial; `MedianPruner` corta
      los intentos claramente peores que la mediana.
    - Los estudios se guardan en SQLite: se pueden interrumpir y reanudar.
    - Muestreador con semilla fija. La reproducibilidad exacta solo se cumple
      en ejecuciones sin interrumpir; al reanudar, el muestreador se reinicia.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import optuna

from apple_seg.core.types import Sample
from apple_seg.data.splits import CLAVE_TRAIN, CLAVE_VAL, load_folds
from apple_seg.evaluation.base import confusion_objetos
from apple_seg.pipeline import FOLDS_PATH, _ajustar, cargar_muestras, run_single
from apple_seg.preprocessing.base import Preprocessor
from apple_seg.segmentation.base import Segmenter

ALMACEN_POR_DEFECTO = Path("results/optuna/estudios.db")
CRITERIOS = ("iou", "object_f1", "media_armonica")

Particiones = list[tuple[list[Sample], list[Sample]]]
Constructor = Callable[[optuna.trial.BaseTrial], tuple[Preprocessor, Segmenter]]


# --------------------------------------------------------------- evaluación


def cargar_particiones(limit: int | None = None) -> Particiones:
    """(train, val) de cada fold, con las imágenes cargadas una sola vez en memoria.

    Con `limit`, solo las N primeras muestras de cada partición (prueba rápida).
    """
    folds = load_folds(FOLDS_PATH)
    recortes = [(f[CLAVE_TRAIN][:limit], f[CLAVE_VAL][:limit]) if limit else (f[CLAVE_TRAIN], f[CLAVE_VAL])
                for f in folds]
    ids = sorted({sid for train, val in recortes for sid in train + val})
    muestras = {m.sample_id: m for m in cargar_muestras(ids)}
    return [([muestras[s] for s in train], [muestras[s] for s in val]) for train, val in recortes]


def cifras_criterio(ious_por_fold: Sequence[Sequence[float]], tp: int, fp: int, fn: int) -> dict[str, float]:
    """Las tres cifras del criterio a partir de los IoU por imagen y los recuentos de objetos.

    - iou: media de las medias de cada fold (como `tabla_cv`);
    - object_f1: 2·TP / (2·TP + FP + FN) con los recuentos acumulados (como
      `Evaluator.summarize`; 1 si no hay ni objetos ni errores);
    - media_armonica: 2·IoU·F1 / (IoU + F1), 0 si ambos son 0.
    """
    iou = float(np.mean([np.mean(fold) for fold in ious_por_fold]))
    denominador = 2 * tp + fp + fn
    f1 = 2 * tp / denominador if denominador else float(fp + fn == 0)
    armonica = 2 * iou * f1 / (iou + f1) if iou + f1 else 0.0
    return {"iou": iou, "object_f1": f1, "media_armonica": armonica}


def evaluar(
    preprocesador: Preprocessor,
    segmentador: Segmenter,
    particiones: Particiones,
    al_terminar_fold: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, float]:
    """Validación cruzada de una configuración; devuelve las tres cifras del criterio.

    `al_terminar_fold(i, cifras_parciales)` se llama tras cada fold con el
    criterio calculado sobre los folds hechos hasta ese momento. Es por donde
    Optuna decide si podar el intento.
    """
    ious_por_fold: list[list[float]] = []
    tp = fp = fn = 0
    for i, (train, val) in enumerate(particiones):
        ajustado = _ajustar(segmentador, preprocesador, train)
        ious = []
        for muestra in val:
            pred = run_single(muestra, preprocesador, ajustado, fold=i).pred_mask
            gt = muestra.gt_mask
            union = (pred | gt).sum()
            ious.append(float((pred & gt).sum() / union) if union else 1.0)
            a, b, c, _ = confusion_objetos(pred, gt)
            tp, fp, fn = tp + a, fp + b, fn + c
        ious_por_fold.append(ious)
        if al_terminar_fold is not None:
            al_terminar_fold(i, cifras_criterio(ious_por_fold, tp, fp, fn))
    cifras = cifras_criterio(ious_por_fold, tp, fp, fn)
    cifras.update({"object_tp": tp, "object_fp": fp, "object_fn": fn})
    return cifras


# ------------------------------------------------------------------ estudios


def _abrir(nombre: str, almacen: Path, semilla: int, crear: bool) -> optuna.Study:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    almacen.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{almacen}"
    if not crear:
        return optuna.load_study(study_name=nombre, storage=url)
    return optuna.create_study(
        study_name=nombre,
        storage=url,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=semilla, multivariate=True, group=True, n_startup_trials=20
        ),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=1),
    )


def optimizar(
    nombre: str,
    construir: Constructor,
    n_intentos: int,
    criterio: str,
    particiones: Particiones,
    *,
    almacen: Path = ALMACEN_POR_DEFECTO,
    semilla: int = 42,
    timeout: float | None = None,
) -> optuna.Study:
    """Crea o reanuda el estudio `nombre` hasta tener `n_intentos` intentos terminados.

    Los intentos ya hechos (completados, podados o fallidos) cuentan: relanzar
    con el mismo `n_intentos` no repite trabajo, y subirlo continúa el estudio.
    Un intento que lanza una excepción se marca como fallido y no detiene el
    estudio; su error queda en el atributo "error" del intento.
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"Criterio desconocido {criterio!r}. Opciones: {CRITERIOS}")
    estudio = _abrir(nombre, almacen, semilla, crear=True)
    hechos = len([t for t in estudio.trials if t.state.is_finished()])
    pendientes = n_intentos - hechos
    if pendientes <= 0:
        print(f"[{nombre}] ya tiene {hechos} intentos (objetivo {n_intentos}): nada que hacer.")
        return estudio
    print(f"[{nombre}] {hechos} intentos previos · lanzando {pendientes} más · criterio: {criterio}")

    def objetivo(trial: optuna.Trial) -> float:
        inicio = time.perf_counter()
        try:
            preprocesador, segmentador = construir(trial)
        except ValueError as error:  # combinación de parámetros no válida para un componente
            trial.set_user_attr("error", repr(error))
            raise optuna.TrialPruned() from error
        trial.set_user_attr("preprocesador", preprocesador.id)
        trial.set_user_attr("segmentador", segmentador.id)

        def informar(fold: int, cifras: dict[str, float]) -> None:
            trial.report(cifras[criterio], fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            cifras = evaluar(preprocesador, segmentador, particiones, informar)
        except optuna.TrialPruned:
            raise
        except Exception as error:
            trial.set_user_attr("error", repr(error))
            raise
        for clave, valor in cifras.items():
            trial.set_user_attr(clave, valor)
        trial.set_user_attr("segundos", time.perf_counter() - inicio)
        return cifras[criterio]

    inicio_estudio = time.perf_counter()

    def progreso(estudio: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        hechos_ahora = len([t for t in estudio.trials if t.state.is_finished()])
        try:
            mejor = f"{estudio.best_value:.3f}"
        except ValueError:
            mejor = "—"
        valor = f"{trial.value:.3f}" if trial.value is not None else trial.state.name.lower()
        transcurrido = (time.perf_counter() - inicio_estudio) / 60
        print(f"  [{nombre}] {hechos_ahora:4d}/{n_intentos} · {valor:>8s} · mejor {mejor} · "
              f"{transcurrido:5.1f} min", flush=True)

    estudio.optimize(
        objetivo, n_trials=pendientes, timeout=timeout, catch=(Exception,), callbacks=[progreso]
    )
    return estudio


def abrir_estudio(nombre: str, almacen: Path = ALMACEN_POR_DEFECTO) -> optuna.Study:
    """Abre un estudio existente (falla si no existe)."""
    return _abrir(nombre, almacen, semilla=0, crear=False)


def mejores_intentos(estudio: optuna.Study, n: int) -> list[optuna.trial.FrozenTrial]:
    """Los `n` mejores intentos completados, de mejor a peor."""
    completos = [t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return sorted(completos, key=lambda t: t.value, reverse=True)[:n]


def reconstruir(construir: Constructor, intento: optuna.trial.FrozenTrial) -> tuple[Preprocessor, Segmenter]:
    """Los componentes de un intento, construidos de nuevo con sus mismos parámetros."""
    return construir(optuna.trial.FixedTrial(intento.params, number=intento.number))
