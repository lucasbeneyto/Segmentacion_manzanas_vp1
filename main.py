"""
Punto de entrada del proyecto: búsqueda de la mejor configuración y medida final.

Flujo completo (desde la raíz del repositorio):

    python main.py optimizar                # un estudio de Optuna por método (horas; reanudable)
    python main.py comparar                 # los mejores de cada método, con las 11 métricas
    python main.py test                     # UNA vez: el ganador sobre las 20 imágenes de test

Optuna prueba el preprocesado, los parámetros del segmentador y el refinado
juntos. Hay un estudio por método y se usa `CRITERIO_SELECCION` en los folds
de `dev`. Con `comparar` medimos los mejores intentos con todas las métricas
y elegimos el ganador. Reservamos `test` para medir esa configuración al final.

Opciones útiles:
    python main.py optimizar --metodos hsv kmeans --intentos 500   # solo algunos métodos, más intentos
    python main.py optimizar --limit 2 --intentos 5                # prueba rápida (estudios aparte)
    python main.py comparar --top 5                                # más candidatos por método

Los estudios se guardan en `results/optuna/estudios.db`. Podemos repetir el
comando para seguir un estudio que quedó a medias.

`--limit N` usa N imágenes por partición y guarda en estudios y carpetas aparte. Sus resultados solo sirven para comprobar que todo encaja, no para elegir.

Metodología: optimizar y comparar miran solo `val` dentro de dev. `test` se ejecuta una vez, al final, con la configuración ya cerrada.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Paquete local al ejecutar main.py directamente, sin instalar el proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from apple_seg.data.splits import (  # noqa: E402
    CLAVE_DEV,
    CLAVE_TEST,
    CLAVE_TRAIN,
    CLAVE_VAL,
    load_folds,
    load_split,
)
from apple_seg.evaluation.distance_metrics import Hausdorff  # noqa: E402
from apple_seg.evaluation.object_metrics import (  # noqa: E402
    CountError,
    ObjectF1,
    ObjectPrecision,
    ObjectRecall,
    PanopticQuality,
)
from apple_seg.evaluation.pixel_metrics import FPR, Accuracy, IoU, Precision, Recall  # noqa: E402
from apple_seg.optimizacion import (  # noqa: E402
    ALMACEN_POR_DEFECTO,
    abrir_estudio,
    cargar_particiones,
    cifras_criterio,
    mejores_intentos,
    optimizar,
    reconstruir,
)
from apple_seg.pipeline import (  # noqa: E402
    FOLDS_PATH,
    RESULTS_DIR,
    SPLIT_PATH,
    cross_validate,
    final_test,
    final_test_externo,
)
from apple_seg.preprocessing import (  # noqa: E402
    AperturaLuminancia,
    Chain,
    ClaheLuminancia,
    EstiramientoPercentiles,
    FiltroBilateral,
    FiltroGaussiano,
    NormalizacionCromatica,
    RealceDoG,
)
from apple_seg.reporting import clasificaciones_cv  # noqa: E402
from apple_seg.segmentation import RefinerChain  # noqa: E402
from apple_seg.segmentation.refiners import (  # noqa: E402
    AperturaMascara,
    CierreMascara,
    FiltroArea,
    FiltroForma,
)
from apple_seg.segmentation.segmenters import (  # noqa: E402
    CrecimientoRegiones,
    KMeansLab,
    MeanShiftLab,
    Otsu,
    UmbralCromatico,
    UmbralFijo,
    UmbralHSV,
    WatershedHSV,
)

# Configuracion de la evaluacion

# Métricas principales: IoU medio entre folds y Object F1 global
METRICAS_PRINCIPALES = [IoU(), ObjectF1()]

# Opciones: "iou", "object_f1" o "media_armonica"
CRITERIO_SELECCION = "media_armonica"

# Más intentos por método para cubrir rangos amplios y pasos finos en los tres bloques
INTENTOS_POR_DEFECTO = 600

# Mejores intentos de cada método que pasan a la comparacion final
TOP_POR_DEFECTO = 3


def metricas_por_defecto() -> list:
    """Las once métricas de la comparación final y del test."""
    return [
        *METRICAS_PRINCIPALES,
        Accuracy(),
        Precision(),
        Recall(),
        FPR(),
        ObjectPrecision(),
        ObjectRecall(),
        PanopticQuality(),
        CountError(),
        Hausdorff(),
    ]


BASELINE = "baseline"


# ESPACIOS DE BÚSQUEDA
# Cada intento de Optuna construye una configuracion completa:
#
#     preprocesado  ->  segmentador (con sus umbrales)  ->  refinado
#
# Rangos de la exploracion (notebooks/01_exploracion.ipynb) y rangos nuevos
# La normalizacion cromática, el estiramiento de a*/b*, FiltroForma y a* frente a b*
# también se prueban aunque rindieran peor en la exploracion
# Sin los refinados Hough y separacion por Watershed: eran lentos y no mejoraban la máscara
#
# Los umbrales se ajustan junto con el preprocesado para que un cambio de color
# no quede penalizado por umbrales calibrados para la imagen original
#
# `umbral_cromatico` usa el canal de la sección 5b del notebook: b* penalizado
# por verdor o amarillez dura en RGB. El umbral se ajusta en `fit` por IoU global,
# como en la exploracion, y no forma parte de la búsqueda de Optuna


def _decimal(trial, nombre: str, minimo: float, maximo: float, paso: float) -> float:
    """suggest_float redondeado: evita ids como alpha=0.45000000000000007."""
    return round(trial.suggest_float(nombre, minimo, maximo, step=paso), 4)


PREPROCESADOS = (
    "ninguno", "gaussiano", "bilateral", "clahe", "apertura_luminancia",
    "realce_dog", "normalizacion_cromatica", "estiramiento",
)


def sugerir_preprocesado(trial):
    """Ningún preprocesado o uno de los siete, con sus parámetros."""
    # Solo se piden los parametros del preprocesador elegido
    tipo = trial.suggest_categorical("preprocesado", PREPROCESADOS)
    if tipo == "ninguno":
        return Chain([], name=BASELINE)
    if tipo == "gaussiano":
        return FiltroGaussiano(
            ksize=trial.suggest_categorical("gauss_ksize", [3, 5, 7, 9]),
            sigma=_decimal(trial, "gauss_sigma", 0.3, 3.0, 0.1),
        )
    if tipo == "bilateral":
        return FiltroBilateral(
            d=trial.suggest_categorical("bilateral_d", [5, 7, 9, 11]),
            sigma_color=trial.suggest_int("bilateral_sigma_color", 10, 150, step=10),
            sigma_space=trial.suggest_int("bilateral_sigma_space", 10, 150, step=10),
        )
    if tipo == "clahe":
        return ClaheLuminancia(
            clip_limit=_decimal(trial, "clahe_clip", 1.0, 6.0, 0.5),
            tile_grid=trial.suggest_categorical("clahe_teselas", [4, 8, 16, 32]),
            espacio=trial.suggest_categorical("clahe_espacio", ["lab", "hsv"]),
        )
    if tipo == "apertura_luminancia":
        return AperturaLuminancia(
            ksize=trial.suggest_categorical("apertura_lum_ksize", [3, 5, 7, 9, 11]),
            espacio=trial.suggest_categorical("apertura_lum_espacio", ["hsv", "lab"]),
        )
    if tipo == "realce_dog":
        # La escala gruesa se define como múltiplo de la fina
        fino = _decimal(trial, "dog_sigma_fino", 0.5, 2.0, 0.25)
        return RealceDoG(
            sigma_fino=fino,
            sigma_grueso=round(fino * _decimal(trial, "dog_factor", 1.5, 4.0, 0.25), 4),
            alpha=_decimal(trial, "dog_alpha", 0.1, 1.0, 0.05),
        )
    if tipo == "normalizacion_cromatica":
        return NormalizacionCromatica()
    p_min, p_max = trial.suggest_categorical(
        "estiramiento_percentiles", ["0.5-99.5", "1-99", "2-98", "3-97", "5-95"]).split("-")
    return EstiramientoPercentiles(
        p_min=float(p_min), p_max=float(p_max),
        canales=tuple(trial.suggest_categorical("estiramiento_canales", ["ab", "Lab"])),
    )


def sugerir_rangos_hsv(trial) -> list:
    """Caja HSV [0, h_max] x [s_min, 255] x [v_min, 255], con caja de rojo opcional."""
    h_max = trial.suggest_int("hsv_h_max", 10, 60)
    s_min = trial.suggest_int("hsv_s_min", 20, 220, step=5)
    v_min = trial.suggest_int("hsv_v_min", 40, 240, step=5)
    rojo = trial.suggest_categorical("hsv_rojo", [0, 160, 165, 170])  # 0 = sin segunda caja
    rangos = [[[0, s_min, v_min], [h_max, 255, 255]]]
    # Segundo intervalo porque el rojo aparece en ambos extremos del tono
    if rojo:
        rangos.append([[rojo, s_min, v_min], [179, 255, 255]])
    return rangos


def sugerir_refinado(trial):
    """Cadena apertura -> área -> cierre -> forma; cada paso puede estar o no.

    El orden es el que funcionó en la exploración: quitar motas antes de
    cerrar (al revés, el cierre une motas en manchas que el filtro ya no quita).
    """
    # En los cuatro pasos, el valor 0 deja el refinador fuera de la cadena
    pasos = []
    apertura = trial.suggest_categorical("ref_apertura", [0, 3, 5, 7, 9])
    if apertura:
        pasos.append(AperturaMascara(ksize=apertura))
    area = trial.suggest_int("ref_area", 0, 600, step=25)
    if area:
        pasos.append(FiltroArea(area_minima=area))
    cierre = trial.suggest_categorical("ref_cierre", [0, 3, 5, 7, 9, 11, 13, 15])
    if cierre:
        pasos.append(CierreMascara(ksize=cierre))
    forma = trial.suggest_categorical("ref_forma", [0.0, 0.15, 0.25, 0.35, 0.5])
    if forma:
        pasos.append(FiltroForma(circularidad_minima=forma))
    return RefinerChain(pasos) if pasos else None


def _segmentador_hsv(trial):
    return UmbralHSV(rangos=sugerir_rangos_hsv(trial))


def _segmentador_umbral_lab(trial):
    return UmbralFijo(
        umbral=trial.suggest_int("umbral", 70, 245),
        invertir=trial.suggest_categorical("invertir", [False, True]),
        canal=trial.suggest_categorical("canal", ["a", "b"]),
    )


def _segmentador_otsu_lab(trial):
    return Otsu(
        invertir=trial.suggest_categorical("invertir", [False, True]),
        canal=trial.suggest_categorical("canal", ["a", "b"]),
    )


def _segmentador_umbral_cromatico(trial):
    # Canal cromático a medida de la sección 5b: b* penalizado por verdor
    # (con alpha) o amarillez dura en RGB. Aquí solo se buscan el modo y, si procede, alpha
    modo = trial.suggest_categorical("crom_modo", ["amarillez_verde", "amarillez_rgb"])
    alpha = _decimal(trial, "crom_alpha", 0.0, 0.60, 0.05) if modo == "amarillez_verde" else 0.0
    return UmbralCromatico(modo=modo, alpha=alpha)


def _segmentador_kmeans(trial):
    return KMeansLab(
        rangos=sugerir_rangos_hsv(trial),
        k=trial.suggest_int("kmeans_k", 2, 14),
        apoyo_minimo=_decimal(trial, "kmeans_apoyo", 0.01, 0.6, 0.01),
        max_muestras=10000,
        semilla=42,
    )


def _segmentador_crecimiento(trial):
    return CrecimientoRegiones(
        rangos=sugerir_rangos_hsv(trial),
        tolerancia=trial.suggest_int("crecimiento_tolerancia", 0, 25),
    )


def _segmentador_watershed(trial):
    return WatershedHSV(
        rangos=sugerir_rangos_hsv(trial),
        fraccion_distancia=_decimal(trial, "watershed_fraccion", 0.1, 0.95, 0.05),
    )


def _segmentador_mean_shift(trial):
    return MeanShiftLab(
        rangos=sugerir_rangos_hsv(trial),
        radio_espacial=trial.suggest_int("mean_shift_radio_espacial", 3, 13, step=2),
        radio_color=trial.suggest_int("mean_shift_radio_color", 5, 50, step=5),
        tolerancia_union=trial.suggest_int("mean_shift_tolerancia_union", 2, 16, step=2),
        apoyo_minimo=_decimal(trial, "mean_shift_apoyo", 0.02, 0.7, 0.05),
    )


# Cada método tiene su propio estudio de Optuna para comparar todos los
# segmentadores con sus mejores hiperparametros
METODOS = {
    "hsv": _segmentador_hsv,
    "umbral_lab": _segmentador_umbral_lab,
    "otsu_lab": _segmentador_otsu_lab,
    "umbral_cromatico": _segmentador_umbral_cromatico,
    "kmeans": _segmentador_kmeans,
    "crecimiento": _segmentador_crecimiento,
    "watershed": _segmentador_watershed,
    "mean_shift": _segmentador_mean_shift,
}


def constructor(metodo: str):
    """Devuelve la función que monta el preprocesado y el segmentador de cada intento."""
    crear_segmentador = METODOS[metodo]

    def construir(trial):
        preprocesado = sugerir_preprocesado(trial)
        segmentador = crear_segmentador(trial)
        segmentador.refiner = sugerir_refinado(trial)
        # El identificador enlaza las filas del CSV con el intento de Optuna
        segmentador.name = f"{metodo}#{trial.number}"
        return preprocesado, segmentador

    return construir


def nombre_estudio(metodo: str, limit: int | None) -> str:
    return metodo if limit is None else f"{metodo}_limit_{limit}"


def nombre_comparacion(limit: int | None) -> str:
    """Carpeta de results/runs de la comparación (cross_validate añade el sufijo de --limit)."""
    return "comparacion" if limit is None else f"comparacion_limit_{limit}"


# UTILIDADES

def _validacion_esperada(limit: int | None = None) -> set[tuple[int, str]]:
    """Pares (fold, imagen) de validación que deben aparecer para cada combinación."""
    folds = load_folds(FOLDS_PATH)
    split = load_split(SPLIT_PATH)
    # Comprobacion de que cada fold reparte todo dev y deja fuera test
    dev, test = set(split[CLAVE_DEV]), set(split[CLAVE_TEST])
    for fold in folds:
        ids = set(fold[CLAVE_TRAIN]) | set(fold[CLAVE_VAL])
        if ids != dev or ids & test:
            raise ValueError("Los folds deben repartir únicamente el conjunto de desarrollo.")
    return {(i, imagen) for i, fold in enumerate(folds) for imagen in fold[CLAVE_VAL][:limit]}


COLUMNAS_CLASIFICACION = [
    ("iou", "media"), ("iou", "std"), ("object_precision", "global"),
    ("object_recall", "global"), ("object_f1", "global"),
    ("media_armonica", "valor"),
    ("object_tp", "total"), ("object_fp", "total"), ("object_fn", "total"),
]


def _imprimir_clasificaciones(orden: dict, etiqueta: str = "", n: int = 10) -> None:
    for nombre, clasificacion in orden.items():
        print(f"\nClasificación por {nombre}{etiqueta} (primeras {n}):")
        print(clasificacion[COLUMNAS_CLASIFICACION].head(n).round(3).to_string())


# COMANDOS


def comando_optimizar(metodos, intentos, limit, almacen, timeout) -> int:
    """Lanza o reanuda un estudio de Optuna por método."""
    desconocidos = set(metodos) - set(METODOS)
    if desconocidos:
        raise ValueError(f"Métodos desconocidos: {sorted(desconocidos)}. Disponibles: {list(METODOS)}")
    print(f"Cargando las imágenes de dev{' (limitadas)' if limit else ''}...")
    # Las mismas imágenes en memoria para los estudios de todos los métodos
    particiones = cargar_particiones(limit)
    resumen = []
    for metodo in metodos:
        estudio = optimizar(
            nombre_estudio(metodo, limit), constructor(metodo), intentos, CRITERIO_SELECCION,
            particiones, almacen=almacen, timeout=timeout,
        )
        completos = [t for t in estudio.trials if t.value is not None]
        mejor = max(completos, key=lambda t: t.value) if completos else None
        resumen.append({
            "método": metodo, "intentos": len(estudio.trials), "completos": len(completos),
            f"mejor {CRITERIO_SELECCION}": mejor.value if mejor else None,
            "iou": mejor.user_attrs.get("iou") if mejor else None,
            "object_f1": mejor.user_attrs.get("object_f1") if mejor else None,
        })
    print(f"\nResumen de la búsqueda (criterio: {CRITERIO_SELECCION}):")
    print(pd.DataFrame(resumen).set_index("método").round(3).to_string())
    print("\nSiguiente paso: python main.py comparar" + (f" --limit {limit}" if limit else ""))
    return 0


def comando_comparar(top, limit, almacen) -> int:
    """Reevalúa los mejores intentos de cada método con las 11 métricas y elige el ganador."""
    pares, registro = [], {}
    for metodo in METODOS:
        try:
            estudio = abrir_estudio(nombre_estudio(metodo, limit), almacen)
        except KeyError:
            print(f"aviso: no hay estudio de '{metodo}'; queda fuera de la comparación.")
            continue
        vistos = set()
        # Margen por si Optuna repitió parametros: solo se toma un intento por configuracion
        for intento in mejores_intentos(estudio, top * 3):
            clave = tuple(sorted(intento.params.items()))
            if clave in vistos:
                continue
            if len(vistos) == top:
                break
            vistos.add(clave)
            preprocesado, segmentador = reconstruir(constructor(metodo), intento)
            pares.append((preprocesado, segmentador))
            registro[segmentador.id] = {"metodo": metodo, "intento": intento.number,
                                        "params": intento.params, "valor_optuna": intento.value}
    if not pares:
        print("No hay intentos completados que comparar. Lanza antes: python main.py optimizar")
        return 1

    # Guardamos cada componente una vez, aunque salga en varias parejas
    preprocesados = list({p.id: p for p, _ in pares}.values())
    segmentadores = list({s.id: s for _, s in pares}.values())
    metricas = metricas_por_defecto()
    nombre = nombre_comparacion(limit)
    tabla = cross_validate("comparacion", preprocesados, segmentadores, metricas, limit=limit, pares=pares)
    if tabla.attrs.get("errores"):
        print("Hay combinaciones fallidas. Consulta params.json.")
        return 1

    # Clasificacion solo si las combinaciones cubren la validacion esperada
    combinaciones = {(p.id, s.id) for p, s in pares}
    orden = clasificaciones_cv(tabla, _validacion_esperada(limit), combinaciones, metricas)
    _imprimir_clasificaciones(orden, " (prueba limitada)" if limit else "", n=len(pares))

    # La primera fila del criterio elegido fija la configuracion que se usará en test
    pre_id, seg_id = orden[CRITERIO_SELECCION].index[0]
    fila = orden[CRITERIO_SELECCION].iloc[0]
    ganador = {
        "criterio": CRITERIO_SELECCION,
        "preprocesador": pre_id,
        "segmentador": seg_id,
        **registro[seg_id],
        "cifras_cv": {"iou_media": fila[("iou", "media")], "iou_std": fila[("iou", "std")],
                      "object_f1_global": fila[("object_f1", "global")],
                      "media_armonica": fila[("media_armonica", "valor")]},
        "candidatos": registro,
    }
    ruta = RESULTS_DIR / nombre / "ganador.json"
    ruta.write_text(json.dumps(ganador, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nGanador por {CRITERIO_SELECCION}: {pre_id} + {seg_id} "
          f"(método {ganador['metodo']}, intento {ganador['intento']}) · guardado en {ruta}")
    if limit is None:
        print("Siguiente paso, UNA sola vez: python main.py test")
    return 0


def comando_test(almacen, forzar: bool) -> int:
    """Mide una única vez el ganador de `comparar` sobre las imágenes de test."""
    # Ganador de la comparacion completa, no de las pruebas con --limit
    ruta = RESULTS_DIR / nombre_comparacion(None) / "ganador.json"
    if not ruta.is_file():
        print("No hay ganador: lanza antes python main.py optimizar y python main.py comparar.")
        return 1
    destino = RESULTS_DIR / "test"
    if (destino / "metrics.csv").is_file() and not forzar:
        print(f"El test ya se ejecutó ({destino}). Repetirlo después de haber visto el resultado lo "
              "invalida como estimación honesta. Si de verdad hace falta: python main.py test --forzar")
        return 1

    ganador = json.loads(ruta.read_text(encoding="utf-8"))
    estudio = abrir_estudio(nombre_estudio(ganador["metodo"], None), almacen)
    intento = next(t for t in estudio.trials if t.number == ganador["intento"])
    preprocesado, segmentador = reconstruir(constructor(ganador["metodo"]), intento)
    print(f"Ganador: {preprocesado.id} + {segmentador.id} (elegido por {ganador['criterio']})")

    tabla = final_test("test", preprocesado, segmentador, metricas_por_defecto())
    # IoU medio sobre test y F1 global con una sola fila de recuentos por imagen
    iou = tabla.loc[tabla["metric"] == "iou", "value"].tolist()
    objetos = tabla[tabla["metric"] == "object_f1"]
    cifras = cifras_criterio([iou], int(objetos["object_tp"].sum()), int(objetos["object_fp"].sum()),
                             int(objetos["object_fn"].sum()))
    print("\nResultado en test (estimación honesta):")
    for clave, valor in cifras.items():
        print(f"  {clave:15s} {valor:.3f}")
    print(f"  (en validación cruzada: {ganador['cifras_cv']})")
    return 0


# Conjunto de test EXTERNO (añadido al final del proyecto). El análisis y la
# discusión se hacen sobre la partición 80/20 interna; esto solo alimenta el
# apéndice de la memoria.
TEST_EXTERNO_IMAGENES = Path("data/manzanas_test_set/imagenes")
TEST_EXTERNO_MASCARAS = Path("data/manzanas_test_set/mascaras")


def comando_test_externo(almacen, forzar: bool) -> int:
    """Evalúa el ganador de `comparar` sobre el conjunto de test externo."""
    ruta = RESULTS_DIR / nombre_comparacion(None) / "ganador.json"
    if not ruta.is_file():
        print("No hay ganador: lanza antes python main.py optimizar y python main.py comparar.")
        return 1
    if not TEST_EXTERNO_IMAGENES.is_dir() or not TEST_EXTERNO_MASCARAS.is_dir():
        print(f"No se encuentra el conjunto externo en {TEST_EXTERNO_IMAGENES} y {TEST_EXTERNO_MASCARAS}.")
        return 1
    destino = RESULTS_DIR / "test_externo"
    if (destino / "metrics.csv").is_file() and not forzar:
        print(f"El test externo ya se ejecutó ({destino}). Para repetirlo: "
              "python main.py test-externo --forzar")
        return 1

    ganador = json.loads(ruta.read_text(encoding="utf-8"))
    estudio = abrir_estudio(nombre_estudio(ganador["metodo"], None), almacen)
    intento = next(t for t in estudio.trials if t.number == ganador["intento"])
    preprocesado, segmentador = reconstruir(constructor(ganador["metodo"]), intento)
    print(f"Ganador: {preprocesado.id} + {segmentador.id} (elegido por {ganador['criterio']})")

    tabla = final_test_externo(
        "test_externo", preprocesado, segmentador, metricas_por_defecto(),
        TEST_EXTERNO_IMAGENES, TEST_EXTERNO_MASCARAS,
    )
    iou = tabla.loc[tabla["metric"] == "iou", "value"].tolist()
    objetos = tabla[tabla["metric"] == "object_f1"]
    cifras = cifras_criterio([iou], int(objetos["object_tp"].sum()), int(objetos["object_fp"].sum()),
                             int(objetos["object_fn"].sum()))
    print("\nResultado en test externo:")
    for clave, valor in cifras.items():
        print(f"  {clave:15s} {valor:.3f}")
    print(f"  (en validación cruzada: {ganador['cifras_cv']})")
    return 0


# EJECUCIÓN PRINCIPAL: MAIN


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Búsqueda de la mejor configuración y medida final.")
    sub = parser.add_subparsers(dest="comando", required=True)

    p = sub.add_parser("optimizar", help="un estudio de Optuna por método (reanudable)")
    p.add_argument("--metodos", nargs="+", default=list(METODOS), choices=list(METODOS))
    p.add_argument("--intentos", type=int, default=INTENTOS_POR_DEFECTO,
                   help=f"intentos por método (por defecto {INTENTOS_POR_DEFECTO})")
    p.add_argument("--timeout", type=float, help="segundos máximos por método")
    p.add_argument("--limit", type=int, help="N imágenes por partición: solo para probar")
    p.add_argument("--almacen", type=Path, default=ALMACEN_POR_DEFECTO)

    p = sub.add_parser("comparar", help="los mejores de cada método, con las 11 métricas")
    p.add_argument("--top", type=int, default=TOP_POR_DEFECTO, help="mejores intentos por método")
    p.add_argument("--limit", type=int, help="usar los estudios de prueba hechos con --limit")
    p.add_argument("--almacen", type=Path, default=ALMACEN_POR_DEFECTO)

    p = sub.add_parser("test", help="medida final del ganador, UNA sola vez")
    p.add_argument("--forzar", action="store_true", help="repetir el test aunque ya exista")
    p.add_argument("--almacen", type=Path, default=ALMACEN_POR_DEFECTO)

    p.add_argument("--limit", type=int)

    pe = sub.add_parser("test-externo", help="evalúa el ganador sobre el conjunto de test externo")
    pe.add_argument("--forzar", action="store_true", help="repetir el test externo aunque ya exista")
    pe.add_argument("--almacen", type=Path, default=ALMACEN_POR_DEFECTO)

    args = parser.parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit <= 0:
        parser.error("--limit debe ser mayor que cero.")
    if args.comando == "optimizar":
        return comando_optimizar(args.metodos, args.intentos, args.limit, args.almacen, args.timeout)
    if args.comando == "comparar":
        return comando_comparar(args.top, args.limit, args.almacen)
    if args.comando == "test-externo":
        return comando_test_externo(args.almacen, args.forzar)
    return comando_test(args.almacen, args.forzar)


if __name__ == "__main__":
    raise SystemExit(main())
