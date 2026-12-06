"""Punto de entrada del proyecto: define los experimentos y lanza el pipeline.

Un experimento es una función que devuelve las listas de componentes a
comparar. Para añadir uno: escribe la función y regístrala en EXPERIMENTOS.

La búsqueda de la mejor configuración se hace por etapas, cada una con su
propia rejilla de hiperparámetros. Ninguna parte de valores fijados a mano:
las que dependen de una etapa anterior leen sus resultados guardados y eligen
solas a los mejores. Orden de ejecución:

    python main.py etapa0_hsv          # rangos HSV
    python main.py etapa0              # cada segmentador solo
    python main.py etapa0_mean_shift   # opcional, lento
    python main.py etapa1              # refinado de la máscara
    python main.py etapa2              # preprocesado
    python main.py etapa3              # pares de preprocesadores
    python main.py etapa4              # combinación conjunta de finalistas
    python main.py etapa4 --fase test --ganador <preprocesador_id>+<segmentador_id>

    python main.py ejemplo --limit 2   # prueba de humo de la infraestructura

`--limit N` usa N imágenes por partición y guarda en una carpeta aparte.
Sus resultados solo sirven para comprobar que todo encaja, no para elegir.

Uso desde un notebook:
    from main import main
    main("etapa0_hsv")

Metodología: primero `--fase cv` para comparar configuraciones (mira `val`,
nunca `test`). Cuando la elección está cerrada, UNA ejecución de
`--fase test` con la combinación ganadora. Ver README, sección 6.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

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
from apple_seg.pipeline import (  # noqa: E402
    FOLDS_PATH,
    RESULTS_DIR,
    SPLIT_PATH,
    cross_validate,
    final_test,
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
from apple_seg.preprocessing.EJEMPLO_preprocesador import EjemploPreprocesador  # noqa: E402
from apple_seg.reporting import clasificaciones_cv, ordenar_media_armonica  # noqa: E402
from apple_seg.segmentation import RefinerChain  # noqa: E402
from apple_seg.segmentation.refiners import (  # noqa: E402
    AperturaMascara,
    CierreMascara,
    FiltroArea,
    FiltroForma,
    ReconstruccionHough,
    SeparacionWatershed,
)
from apple_seg.segmentation.refiners.EJEMPLO_refinador import EjemploRefinador  # noqa: E402
from apple_seg.segmentation.segmenters import (  # noqa: E402
    CrecimientoRegiones,
    KMeansLab,
    MeanShiftLab,
    Otsu,
    UmbralFijo,
    UmbralHSV,
    WatershedHSV,
)
from apple_seg.segmentation.segmenters.EJEMPLO_segmentador import (  # noqa: E402
    EjemploSegmentador,
    EjemploSegmentadorConAjuste,
)


# -------------------------------------------------- configuración de evaluación

# Métricas principales: IoU medio entre folds y Object F1 global.
METRICAS_PRINCIPALES = [IoU(), ObjectF1()]

# Opciones: "iou", "object_f1" o "media_armonica".
CRITERIO_SELECCION = "media_armonica"


def metricas_por_defecto() -> list:
    """Las once métricas de los experimentos por etapas."""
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


def experimento_ejemplo() -> dict:
    """EJEMPLO / prueba de humo: 2 preprocesadores x 2 segmentadores x 2 métricas.

    Usa solo las plantillas `EJEMPLO_*`. Es el único experimento que ejercita a
    la vez un preprocesador en cadena, un segmentador con `fit` y un refinador,
    todos implementados: si `python main.py ejemplo --limit 2` falla, el
    problema está en la infraestructura, no en un método.
    """
    return {
        "preprocesadores": [
            Chain([], name=BASELINE),  # obligatorio: sin preprocesar, para medir la mejora
            Chain(
                [EjemploPreprocesador(delta=20), EjemploPreprocesador(delta=-10)],
                name="ejemplo_dos_pasos",
            ),
        ],
        "segmentadores": [
            EjemploSegmentador(umbral=150, refiner=EjemploRefinador(ksize=5), name="umbral_fijo"),
            EjemploSegmentadorConAjuste(percentil=10.0, name="umbral_ajustado"),
        ],
        "metricas": [IoU(), Precision()],
    }


# ============================================================================
# BÚSQUEDA POR ETAPAS
#
#   etapa0_hsv         rangos HSV (máscara candidata de casi todos los métodos)
#   etapa0             cada segmentador solo, con su rejilla y con los 3 mejores
#                      rangos de etapa0_hsv
#   etapa0_mean_shift  lo mismo para Mean Shift, aparte por lento (opcional)
#   etapa1             refinadores, sueltos y en cadena, sobre los 3 mejores
#                      segmentadores de etapa0
#   etapa2             preprocesadores sueltos sobre los 2 mejores de etapa1
#   etapa3             pares ordenados de los 3 mejores preprocesadores de etapa2
#   etapa4             combinación conjunta de los finalistas de cada bloque
#
# Cada etapa explora una rejilla amplia de los hiperparámetros de los métodos
# que introduce, sin partir de ningún valor previo. Lo que hereda de etapas
# anteriores lo elige ella misma a partir de sus resultados guardados en
# results/runs/<etapa>/ (ver `_ranking`), nunca de valores copiados a mano.
#
# Limitación conocida: los umbrales de los segmentadores se eligen en la
# etapa 0, sobre la imagen original. Un preprocesado que cambie el color
# (CLAHE, normalización cromática) los desplaza, y en etapa2 sale penalizado.
# La solución es que los umbrales se aprendan en `fit` para cada combinación;
# hasta entonces, hay que tenerlo en cuenta al interpretar la etapa 2.
# ============================================================================


# ------------------------------------------------------------------ utilidades


def variantes(clase, prefijo: str, fijos: dict | None = None, **rejilla) -> list:
    """Una instancia de `clase` por cada combinación de valores de la rejilla.

    variantes(KMeansLab, "kmeans", {"rangos": R}, k=[5, 8], apoyo_minimo=[0.1, 0.2])
    -> 4 instancias llamadas "kmeans[k=5,apoyo_minimo=0.1]", etc.
    """
    fijos = fijos or {}
    claves = list(rejilla)
    instancias = []
    for valores in itertools.product(*(rejilla[clave] for clave in claves)):
        params = dict(zip(claves, valores))
        sufijo = ",".join(f"{clave}={valor}" for clave, valor in params.items())
        nombre = f"{prefijo}[{sufijo}]" if sufijo else prefijo
        instancias.append(clase(**fijos, **params, name=nombre))
    return instancias


def con_refinadores(segmentadores: list, refinadores: list) -> list:
    """Producto segmentador x refinador, como copias independientes.

    Un `None` en `refinadores` es la variante sin refinar. El nombre de cada
    copia es "<segmentador>|<refinador>", para distinguirlas en las tablas.
    """
    combinados = []
    for segmentador in segmentadores:
        for refinador in refinadores:
            copia = copy.deepcopy(segmentador)
            copia.refiner = copy.deepcopy(refinador)
            copia.name = segmentador.id if refinador is None else f"{segmentador.id}|{refinador.id}"
            combinados.append(copia)
    return combinados


def rangos_hsv(h_max: int, h_rojo: int | None, s_min: int, v_min: int) -> list:
    """Rango HSV [0, h_max] (rojo-naranja-amarillo-verde) y, si `h_rojo` no es
    None, un segundo rango [h_rojo, 179] para el rojo del otro extremo del tono."""
    rangos = [[[0, s_min, v_min], [h_max, 255, 255]]]
    if h_rojo is not None:
        rangos.append([[h_rojo, s_min, v_min], [179, 255, 255]])
    return rangos


# ----------------------------------------------- selección entre etapas


def _validacion_esperada(limit: int | None = None) -> set[tuple[int, str]]:
    """Pares (fold, imagen) de validación que deben aparecer para cada combinación."""
    folds = load_folds(FOLDS_PATH)
    split = load_split(SPLIT_PATH)
    dev, test = set(split[CLAVE_DEV]), set(split[CLAVE_TEST])
    for fold in folds:
        ids = set(fold[CLAVE_TRAIN]) | set(fold[CLAVE_VAL])
        if ids != dev or ids & test:
            raise ValueError("Los folds deben repartir únicamente el conjunto de desarrollo.")
    return {(i, imagen) for i, fold in enumerate(folds) for imagen in fold[CLAVE_VAL][:limit]}


def _ranking(etapas: tuple[str, ...], eje: str) -> tuple[str, ...]:
    """Ids del eje ("segmenter_id" o "preprocessor_id") ordenados de mejor a peor.

    Un id cuenta por su mejor combinación según el criterio configurado.
    Rechaza resultados limitados, parciales o incompatibles con la validación actual.
    """
    return _ranking_con_criterio(etapas, eje, CRITERIO_SELECCION)


@lru_cache(maxsize=None)
def _ranking_con_criterio(etapas: tuple[str, ...], eje: str, criterio: str) -> tuple[str, ...]:
    columnas = {"iou": ("iou", "media"), "object_f1": ("object_f1", "global")}
    if criterio not in (*columnas, "media_armonica"):
        raise ValueError(f"CRITERIO_SELECCION no válido: {criterio!r}.")

    tablas = []
    metricas = metricas_por_defecto()
    ids_metricas = {metrica.id for metrica in metricas}
    validacion = _validacion_esperada()
    for etapa in etapas:
        carpeta = RESULTS_DIR / etapa
        if not all((carpeta / fichero).is_file() for fichero in ("metrics.csv", "params.json")):
            raise RuntimeError(
                f"Este experimento elige a partir de los resultados de '{etapa}', que aún "
                f"no se ha ejecutado. Lánzalo antes: python main.py {etapa}"
            )
        params = json.loads((carpeta / "params.json").read_text(encoding="utf-8"))
        if params.get("limit") is not None:
            raise RuntimeError(
                f"El último run de '{etapa}' se hizo con --limit {params['limit']}: sus "
                f"resultados no valen para elegir. Relánzalo completo: python main.py {etapa}"
            )
        if (
            params.get("fase") != "cv"
            or "limit" not in params
            or params.get("errores") != []
            or {m["id"] for m in params.get("metricas", [])} != ids_metricas
            or not params.get("preprocesadores")
            or not params.get("segmentadores")
        ):
            raise RuntimeError(f"Resultados incompletos o incompatibles de '{etapa}'. Relánzala.")
        combinaciones = {
            (pre["id"], seg["id"])
            for pre in params["preprocesadores"]
            for seg in params["segmentadores"]
        }
        try:
            tabla = pd.read_csv(carpeta / "metrics.csv")
            orden = clasificaciones_cv(tabla, validacion, combinaciones, metricas)
        except ValueError as error:
            mensaje = f"Resultados incompatibles de '{etapa}': {error} Relánzala."
            raise RuntimeError(mensaje) from error
        tablas.append(orden[criterio])

    # Una variante puede aparecer en dos etapas; no mezclamos sus recuentos.
    tabla = pd.concat(tablas)
    if criterio == "media_armonica":
        tabla = ordenar_media_armonica(tabla)
    else:
        metrica = next(m for m in metricas if m.id == criterio)
        tabla = tabla.sort_values(
            columnas[criterio], ascending=not metrica.higher_is_better, kind="stable"
        )
    return tuple(dict.fromkeys(tabla.index.get_level_values(eje)))


def _clave(componente) -> str | None:
    return None if componente is None else componente.id


def _seleccionar(
    candidatos: list, ranking: tuple[str, ...], n: int, origen: str, distintos: bool = False
) -> list:
    """Copias de los `n` primeros candidatos según `ranking`.

    Con `distintos=True` se queda con la mejor variante de cada método (clase)
    y salta las demás: así los finalistas son métodos diferentes y no, por
    ejemplo, tres K-means que solo cambian en un parámetro.

    Comprueba que los resultados guardados corresponden exactamente a los
    candidatos que define hoy el código: si la rejilla de una etapa cambió
    después de ejecutarla, hay que relanzarla.
    """
    por_id = {_clave(c): c for c in candidatos}
    if set(ranking) != set(por_id):
        sin_resultado = sorted(str(i) for i in set(por_id) - set(ranking))[:3]
        sobrantes = sorted(str(i) for i in set(ranking) - set(por_id))[:3]
        raise RuntimeError(
            f"Los resultados guardados de {origen} no corresponden a su definición actual "
            f"(sin resultado: {sin_resultado}; ya no definidos: {sobrantes}). "
            f"Relanza esa etapa."
        )
    elegidos, clases = [], set()
    for i in ranking:
        candidato = por_id[i]
        if distintos and type(candidato) in clases:
            continue
        clases.add(type(candidato))
        elegidos.append(copy.deepcopy(candidato))
        if len(elegidos) == n:
            break
    return elegidos


def finalistas_hsv(n: int = 3) -> list:
    """Los `n` mejores umbrales HSV de etapa0_hsv."""
    candidatos = experimento_etapa0_hsv()["segmentadores"]
    return _seleccionar(candidatos, _ranking(("etapa0_hsv",), "segmenter_id"), n, "etapa0_hsv")


def finalistas_etapa0(n: int = 3) -> list:
    """Los `n` mejores métodos de segmentación de etapa0 (y etapa0_mean_shift, si
    existe), cada uno con su mejor variante y sin refinar."""
    etapas = ["etapa0"]
    candidatos = experimento_etapa0()["segmentadores"]
    if (RESULTS_DIR / "etapa0_mean_shift" / "metrics.csv").is_file():
        etapas.append("etapa0_mean_shift")
        candidatos += experimento_etapa0_mean_shift()["segmentadores"]
    else:
        print("aviso: etapa0_mean_shift no se ha ejecutado; Mean Shift queda fuera de los finalistas.")
    ranking = _ranking(tuple(etapas), "segmenter_id")
    return _seleccionar(candidatos, ranking, n, " + ".join(etapas), distintos=True)


def finalistas_etapa1(n: int = 2) -> list:
    """Los `n` mejores métodos de segmentación de etapa1, cada uno con su mejor refinado."""
    candidatos = experimento_etapa1()["segmentadores"]
    return _seleccionar(candidatos, _ranking(("etapa1",), "segmenter_id"), n, "etapa1", distintos=True)


def refinadores_finalistas(n: int = 3) -> list:
    """Los `n` mejores refinados de etapa1 (puede incluir None, sin refinar).

    Cada refinado cuenta por la mejor combinación segmentador|refinado en la
    que aparece.
    """
    _seleccionar(  # valida que los resultados de etapa1 están al día
        experimento_etapa1()["segmentadores"], _ranking(("etapa1",), "segmenter_id"), 1, "etapa1"
    )
    por_id = {_clave(r): r for r in refinadores_etapa1()}
    elegidos: list = []
    for segmentador_id in _ranking(("etapa1",), "segmenter_id"):
        refinado_id = segmentador_id.split("|", 1)[1] if "|" in segmentador_id else None
        if refinado_id not in [_clave(r) for r in elegidos]:
            elegidos.append(copy.deepcopy(por_id[refinado_id]))
        if len(elegidos) == n:
            break
    return elegidos


def finalistas_etapa2(n: int = 3) -> list:
    """Los `n` mejores preprocesadores de etapa2, cada uno con su mejor variante y
    sin contar el baseline (con él no hay nada que emparejar en la etapa 3)."""
    candidatos = experimento_etapa2()["preprocesadores"]
    ranking = _ranking(("etapa2",), "preprocessor_id")
    elegidos = _seleccionar(candidatos, ranking, n + 1, "etapa2", distintos=True)
    return [p for p in elegidos if p.id != BASELINE][:n]


def finalistas_etapa3(n: int = 3) -> list:
    """Los `n` mejores preprocesados (sueltos o en par) de etapa3, baseline incluido."""
    candidatos = experimento_etapa3()["preprocesadores"]
    return _seleccionar(candidatos, _ranking(("etapa3",), "preprocessor_id"), n, "etapa3")


# ------------------------------------------------------------------- rejillas


def refinadores_etapa1() -> list:
    """Candidatos de refinado de la etapa 1. `None` es la variante sin refinar."""
    hough = [
        ReconstruccionHough(
            param2=p2, radio_minimo=rmin, radio_maximo=rmax,
            name=f"hough[param2={p2},radios={rmin}-{rmax}]",
        )
        for p2 in (15, 25, 35)
        for rmin, rmax in ((5, 40), (10, 80), (20, 120))
    ]
    cadenas = [
        RefinerChain(
            [CierreMascara(ksize=c), AperturaMascara(ksize=a), FiltroArea(area_minima=area)],
            name=f"cierre{c}>apertura{a}>area{area}",
        )
        for c in (5, 9) for a in (3, 7) for area in (100, 400)
    ] + [
        RefinerChain(
            [AperturaMascara(ksize=a), FiltroArea(area_minima=area)],
            name=f"apertura{a}>area{area}",
        )
        for a in (3, 7) for area in (100, 400)
    ]
    return [
        None,
        *variantes(AperturaMascara, "apertura", ksize=[3, 5, 7, 9], iteraciones=[1, 2]),
        *variantes(CierreMascara, "cierre", ksize=[5, 7, 9, 11], iteraciones=[1, 2]),
        *variantes(FiltroArea, "area", area_minima=[50, 100, 200, 400, 800]),
        *variantes(FiltroForma, "forma", circularidad_minima=[0.2, 0.35, 0.5, 0.65]),
        *variantes(SeparacionWatershed, "separacion", fraccion_distancia=[0.4, 0.5, 0.6, 0.7]),
        *hough,
        *cadenas,
    ]


def preprocesadores_etapa2() -> list:
    """Candidatos de preprocesado de la etapa 2, cada uno suelto."""
    estiramientos = [
        EstiramientoPercentiles(
            p_min=p_min, p_max=p_max, canales=canales,
            name=f"estiramiento[p={p_min}-{p_max},canales={''.join(canales)}]",
        )
        for p_min, p_max in ((1, 99), (2, 98), (5, 95))
        for canales in (("a", "b"), ("L", "a", "b"))
    ]
    return [
        Chain([], name=BASELINE),
        *variantes(FiltroGaussiano, "gauss", ksize=[3, 5, 7], sigma=[0.8, 1.5]),
        *variantes(FiltroBilateral, "bilateral", d=[5, 9], sigma_color=[25, 75], sigma_space=[25, 75]),
        *variantes(
            ClaheLuminancia, "clahe",
            clip_limit=[1.0, 2.0, 4.0], tile_grid=[4, 8, 16], espacio=["lab", "hsv"],
        ),
        NormalizacionCromatica(name="rgb_normalizado"),
        *estiramientos,
        *variantes(AperturaLuminancia, "apertura_lum", ksize=[3, 5, 7], espacio=["hsv", "lab"]),
        *variantes(RealceDoG, "dog", alpha=[0.2, 0.4, 0.6]),
    ]


# --------------------------------------------------------------------- etapas


def experimento_etapa0_hsv() -> dict:
    """Etapa 0a. ¿Qué rangos HSV separan mejor las manzanas?

    Es la máscara candidata o de semillas de K-means, crecimiento de regiones,
    Watershed y Mean Shift, así que va primero. Rejilla amplia sobre todo el
    rango plausible, sin partir de ningún valor previo:
        H máximo del primer rango: 25, 35, 45, 55 (del amarillo al verde)
        Segundo rango de rojo:     desde 160, desde 170, o ninguno
        S mínima:                  40, 80, 120, 160
        V mínimo:                  60, 100, 140, 180, 220
    4 x 3 x 4 x 5 = 240 combinaciones. ~3 s por combinación: unos 12 minutos.
    """
    rejilla = itertools.product(
        [25, 35, 45, 55], [160, 170, None], [40, 80, 120, 160], [60, 100, 140, 180, 220]
    )
    return {
        "preprocesadores": [Chain([], name=BASELINE)],
        "segmentadores": [
            UmbralHSV(
                rangos=rangos_hsv(h_max, h_rojo, s_min, v_min),
                name=f"hsv[h={h_max},rojo={h_rojo if h_rojo is not None else 'no'},s={s_min},v={v_min}]",
            )
            for h_max, h_rojo, s_min, v_min in rejilla
        ],
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa0() -> dict:
    """Etapa 0b. ¿Cómo rinde cada segmentador por sí solo?

    Sin preprocesado ni refinado. Cada método con una rejilla de sus
    hiperparámetros; los que usan una máscara HSV, además, con cada uno de los
    3 mejores rangos de etapa0_hsv (el mejor rango para umbralizar no tiene por
    qué ser el mejor como semilla). 81 segmentadores:
        umbral HSV (3 mejores rangos)                       3
        umbral fijo en a* (5 umbrales x invertir)          10
        Otsu en a* (invertir)                               2
        K-means (K 3/5/8 x apoyo 4 valores x 3 rangos)     36
        crecimiento de regiones (5 tolerancias x 3 rangos) 15
        Watershed (5 fracciones x 3 rangos)                15
    Requiere: etapa0_hsv. Mean Shift va aparte, en etapa0_mean_shift.
    """
    rangos = finalistas_hsv(3)
    segmentadores = [
        *rangos,
        *variantes(UmbralFijo, "umbral_a", umbral=[112, 120, 128, 136, 144], invertir=[False, True]),
        *variantes(Otsu, "otsu_a", invertir=[False, True]),
    ]
    for hsv in rangos:
        fijos = {"rangos": hsv.rangos}
        segmentadores += variantes(
            KMeansLab, f"kmeans@{hsv.id}", {**fijos, "max_muestras": 10000, "semilla": 42},
            k=[3, 5, 8], apoyo_minimo=[0.05, 0.10, 0.20, 0.35],
        )
        segmentadores += variantes(
            CrecimientoRegiones, f"crecimiento@{hsv.id}", fijos, tolerancia=[0, 2, 4, 6, 8]
        )
        segmentadores += variantes(
            WatershedHSV, f"watershed@{hsv.id}", fijos, fraccion_distancia=[0.3, 0.4, 0.5, 0.6, 0.7]
        )
    return {
        "preprocesadores": [Chain([], name=BASELINE)],
        "segmentadores": segmentadores,
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa0_mean_shift() -> dict:
    """Etapa 0c. Mean Shift, aparte por su coste (segundos por imagen).

    Rejilla radio espacial (3, 7) x radio de color (10, 20) x apoyo mínimo
    (0.20, 0.35, 0.50) = 12, con el mejor rango de etapa0_hsv como apoyo, más
    ese umbral HSV de referencia. Opcional: si no se ejecuta, Mean Shift queda
    fuera de los finalistas. Conviene estimar antes el tiempo con --limit 2.
    Requiere: etapa0_hsv.
    """
    (hsv,) = finalistas_hsv(1)
    return {
        "preprocesadores": [Chain([], name=BASELINE)],
        "segmentadores": [
            hsv,
            *variantes(
                MeanShiftLab, f"mean_shift@{hsv.id}", {"rangos": hsv.rangos, "tolerancia_union": 6},
                radio_espacial=[3, 7], radio_color=[10, 20], apoyo_minimo=[0.20, 0.35, 0.50],
            ),
        ],
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa1() -> dict:
    """Etapa 1. ¿Cuánto aporta el refinado de la máscara?

    Cada refinador suelto con su rejilla, más cadenas cierre > apertura > área
    y apertura > área, sobre los 3 mejores métodos de la etapa 0 (la mejor
    variante de cada uno). Incluye
    la variante sin refinar como referencia. 51 refinados x 3 = 153.
    Requiere: etapa0 (y etapa0_mean_shift si se quiere contar con Mean Shift),
    y los `apply` de los refinadores (si no, se registran como fallidos).
    """
    return {
        "preprocesadores": [Chain([], name=BASELINE)],
        "segmentadores": con_refinadores(finalistas_etapa0(3), refinadores_etapa1()),
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa2() -> dict:
    """Etapa 2. ¿Qué preprocesado ayuda, y a qué segmentador?

    Cada preprocesador suelto con su rejilla, más el baseline, sobre los 2
    mejores segmentadores de la etapa 1 (ya con su refinado). 49 x 2 = 98.
    Requiere: etapa1 y los `apply` de los preprocesadores.
    Ver la "limitación conocida" de la cabecera de la búsqueda por etapas.
    """
    return {
        "preprocesadores": preprocesadores_etapa2(),
        "segmentadores": finalistas_etapa1(2),
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa3() -> dict:
    """Etapa 3. ¿Suman los mejores preprocesados?

    Pares ordenados (A antes que B) de los 3 mejores preprocesadores de la
    etapa 2 (tres métodos distintos, con su mejor variante), cada uno suelto
    y el baseline: 1 + 3 + 6 = 10 preprocesados, sobre
    los 2 mejores segmentadores de la etapa 1. 20 combinaciones.
    Requiere: etapa2.
    """
    finalistas = finalistas_etapa2(3)
    pares = [
        Chain([copy.deepcopy(a), copy.deepcopy(b)], name=f"{a.id}>{b.id}")
        for a, b in itertools.permutations(finalistas, 2)
    ]
    return {
        "preprocesadores": [Chain([], name=BASELINE), *finalistas, *pares],
        "segmentadores": finalistas_etapa1(2),
        "metricas": metricas_por_defecto(),
    }


def experimento_etapa4() -> dict:
    """Etapa 4. Combinación conjunta de los finalistas de cada bloque.

    Las etapas anteriores eligen cada bloque con los demás fijos; aquí se
    cruzan a la vez los 3 mejores preprocesados (etapa 3), los 2 mejores
    segmentadores (etapa 0) y los 3 mejores refinados (etapa 1), para
    recuperar interacciones que la búsqueda por bloques haya dejado fuera.
    3 x (2 x 3) = 18 combinaciones.
    Requiere: etapa3. La ganadora es la que pasa, una sola vez, a --fase test.
    """
    return {
        "preprocesadores": finalistas_etapa3(3),
        "segmentadores": con_refinadores(finalistas_etapa0(2), refinadores_finalistas(3)),
        "metricas": metricas_por_defecto(),
    }


EXPERIMENTOS = {
    "ejemplo": experimento_ejemplo,
    "etapa0_hsv": experimento_etapa0_hsv,
    "etapa0": experimento_etapa0,
    "etapa0_mean_shift": experimento_etapa0_mean_shift,
    "etapa1": experimento_etapa1,
    "etapa2": experimento_etapa2,
    "etapa3": experimento_etapa3,
    "etapa4": experimento_etapa4,
}


# ---------------------------------------------------------------------- main


def main(
    experimento: str = "ejemplo",
    fase: str = "cv",
    ganador: str | None = None,
    limit: int | None = None,
) -> int:
    """Lanza un experimento.

    Args:
        experimento: Clave de EXPERIMENTOS.
        fase: "cv" (validación cruzada en dev) o "test" (medida final).
        ganador: Solo con fase="test": "<preprocesador_id>+<segmentador_id>",
            tal como aparece en la tabla de validación cruzada.
        limit: Solo con fase="cv": usa N muestras por partición (prueba rápida).
    """
    if experimento not in EXPERIMENTOS:
        raise ValueError(f"Experimento desconocido '{experimento}'. Disponibles: {sorted(EXPERIMENTOS)}")
    if limit is not None and limit <= 0:
        raise ValueError("limit debe ser mayor que cero.")
    componentes = EXPERIMENTOS[experimento]()

    if fase == "cv":
        validacion = _validacion_esperada(limit)
        tabla = cross_validate(experimento, **componentes, limit=limit)
        _ranking_con_criterio.cache_clear()
        if tabla.attrs.get("errores"):
            print("Hay combinaciones fallidas. Consulta params.json.")
            return 1
        if experimento != "ejemplo":
            combinaciones = {
                (pre.id, seg.id)
                for pre in componentes["preprocesadores"]
                for seg in componentes["segmentadores"]
            }
            try:
                orden = clasificaciones_cv(
                    tabla, validacion, combinaciones, componentes["metricas"]
                )
            except ValueError as error:
                print(f"No se generan clasificaciones: {error}")
                return 1
            columnas = [
                ("iou", "media"), ("iou", "std"), ("object_precision", "global"),
                ("object_recall", "global"), ("object_f1", "global"),
                ("media_armonica", "valor"),
                ("object_tp", "total"), ("object_fp", "total"), ("object_fn", "total"),
            ]
            etiqueta = " (prueba limitada)" if limit is not None else ""
            for nombre, clasificacion in orden.items():
                print(f"\nClasificación por {nombre}{etiqueta} (primeras 10):")
                print(clasificacion[columnas].head(10).round(3).to_string())
        return 0

    if fase == "test":
        if not ganador or ganador.count("+") != 1:
            raise ValueError("La fase test necesita --ganador <preprocesador_id>+<segmentador_id>.")
        pre_id, seg_id = ganador.split("+")
        preprocesador = _por_id(componentes["preprocesadores"], pre_id, "preprocesador")
        segmentador = _por_id(componentes["segmentadores"], seg_id, "segmentador")
        final_test(f"{experimento}_test", preprocesador, segmentador, componentes["metricas"])
        return 0

    raise ValueError(f"Fase desconocida '{fase}': usa 'cv' o 'test'.")


def _por_id(componentes: list, id_: str, tipo: str):
    for componente in componentes:
        if componente.id == id_:
            return componente
    raise ValueError(f"No hay ningún {tipo} con id '{id_}'. Disponibles: {[c.id for c in componentes]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lanza un experimento del proyecto.")
    parser.add_argument("experimento", choices=sorted(EXPERIMENTOS))
    parser.add_argument("--fase", choices=("cv", "test"), default="cv")
    parser.add_argument("--ganador", help="solo con --fase test: <preprocesador_id>+<segmentador_id>")
    parser.add_argument("--limit", type=int, help="solo con --fase cv: N muestras por partición")
    args = parser.parse_args()
    raise SystemExit(main(args.experimento, args.fase, args.ganador, args.limit))
