# Segmentación de manzanas en árbol — Visión por Computador I (2026/2027)

Sistema de visión **clásico** (sin aprendizaje profundo) que identifica las manzanas
presentes en el árbol situado frente al robot recolector, y marco experimental para
medir objetivamente qué combinación de técnicas funciona mejor.

> **Entregas:** código + memoria el **9 de diciembre de 2026**; defensa (10 min) el
> **15 de diciembre de 2026**. La memoria debe incluir la declaración de uso de
> herramientas de IA (plantilla en [docs/memoria.md](docs/memoria.md)).

---

## 1. Qué es este documento

Este README es el **contrato** entre las partes del sistema. Describe las clases padre
de cada bloque y las reglas que deben cumplir sus implementaciones. Si cada persona
respeta el contrato de su bloque, **cualquier** preprocesador se puede combinar con
**cualquier** segmentador y evaluar con **cualquier** métrica, sin tocar el pipeline.

Regla de oro: **se programa contra las clases padre, nunca contra una implementación concreta.**

---

## 2. Arquitectura

```
                             main.py
                (listas de preprocesadores, segmentadores y métricas)
                                │
                                ▼
   data          preprocessing        segmentation          evaluation        reporting
┌──────────┐   ┌────────────────┐   ┌───────────────┐   ┌───────────────┐   ┌──────────┐
│ImageLoader│──▶│  Preprocessor  │──▶│   Segmenter   │──▶│    Metric     │──▶│ tablas + │
│  Sample   │   │   (+ Chain)    │   │ (+MaskRefiner)│   │ (+ confusion) │   │ figuras  │
└──────────┘   └────────────────┘   └───────────────┘   └───────────────┘   └──────────┘
      imagen BGR        imagen BGR          máscara bool        float (por imagen)
      + máscara GT      (misma H,W)         (misma H,W)
                          └────── pipeline.cross_validate / final_test ──────┘
```

Dependencias permitidas: `pipeline → bloques → core`. **Ningún bloque importa de `pipeline` ni de otro bloque hermano.**

Un experimento es código Python: listas de objetos que se pasan al pipeline. No hay
ficheros de configuración ni registro de componentes; ver
[docs/decisiones.md](docs/decisiones.md), entrada 2026-12-01.

### Estructura de carpetas

```
Proyecto_VP_segmentacion/
├── README.md                    ← este contrato
├── main.py                      espacios de búsqueda y comandos optimizar / comparar / test
├── pyproject.toml / requirements.txt
├── configs/
│   ├── split.json               partición dev/test fija (la genera make_split.py)
│   └── folds.json               folds {train, val} dentro de dev (idem)
├── data/                        dataset (no versionado) — ver data/README.md
├── docs/                        guion de la memoria, registro de decisiones y
│                                resultados históricos (resultados_historicos.md)
├── notebooks/                   exploración y depuración puntual
├── results/runs/<nombre>/       métricas, parámetros y figuras de cada ejecución
├── scripts/
│   ├── make_split.py            genera configs/split.json y folds.json (una sola vez)
│   └── explore_dataset.py       estadísticas e histogramas de color del dataset
├── src/apple_seg/
│   ├── core/types.py   tipos comunes (Sample, Prediction, Mask...)
│   ├── data/           ImageLoader, AppleDataset, splits
│   ├── preprocessing/  BLOQUE 1  (base.py + un fichero por preprocesador)
│   ├── segmentation/   BLOQUE 2  (base.py, segmenters/, refiners/)
│   ├── evaluation/     BLOQUE 3  (base.py, evaluator.py + métricas de píxel, objeto y distancia)
│   ├── pipeline.py     cross_validate(), final_test()
│   ├── optimizacion.py búsqueda de hiperparámetros con Optuna
│   └── reporting.py    tablas y figuras de la memoria
└── tests/              test_contracts.py verifica automáticamente este README
```

---

## 3. Tipos comunes (`apple_seg.core.types`)

Son el idioma del sistema. **No negociables.**

| Concepto | Representación |
|---|---|
| Imagen en color | `np.ndarray (H, W, 3)`, `uint8`, canales **BGR** (como `cv2.imread`) |
| Imagen en gris | `np.ndarray (H, W)`, `uint8` |
| Máscara | `np.ndarray (H, W)`, `bool`, `True` = píxel de manzana |

- `Sample(sample_id, image, gt_mask, meta)` — lo que entrega el loader.
- `Prediction(sample_id, pred_mask, preprocessor_id, segmenter_id, runtime_s, fold, intermediate)` — lo que produce el pipeline y consume la evaluación.
- `as_mask(array)` — único punto donde se decide qué es un píxel positivo al cargar.

---

## 4. Las cuatro clases padre

Todas comparten la misma mecánica de identificación: un `name` que puede fijarse
como atributo de clase (nombre por defecto de todas las instancias, como hacen las
métricas: `name = "iou"`) o pasarse al constructor (solo esa instancia, como hacen
los experimentos de `main.py`: `UmbralHSV(..., name="hsv_estricto")`). Si no
hay ninguno, se genera a partir de la clase y sus parámetros
(`EjemploSegmentador(umbral=150)`), de modo que dos configuraciones del mismo método
nunca se confunden. **Un `name` no puede
contener `+`**, que separa preprocesador y segmentador en el id de cada combinación.

### 4.1 `data.ImageLoader` — carga de imágenes

```python
class ImageLoader(ABC):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Sample: ...
    def sample_ids(self) -> list[str]: ...
    def __iter__(self) -> Iterator[Sample]          # ya implementado en la base
    def index_of(self, sample_id: str) -> int       # ya implementado en la base
    def get_by_id(self, sample_id: str) -> Sample   # ya implementado en la base
```

**Contrato**

1. Devuelve imágenes **BGR uint8** y máscaras **bool**, pase lo que pase en disco.
2. Es el **único** módulo que lee ficheros del dataset.
3. Si redimensiona, la máscara se reescala con interpolación `NEAREST`, y el tamaño
   original queda en `Sample.meta["original_size"]` para poder revertirlo.
4. Los splits se guardan **por identificador de muestra, no por índice**, para que
   sigan siendo válidos al añadir imágenes al dataset. `index_of` y `get_by_id` son el
   puente, están implementados en la clase padre sobre `sample_ids()` y los hereda
   cualquier loader sin escribir código.

Solo hay que implementar los tres métodos abstractos (`__len__`, `__getitem__`,
`sample_ids`); la iteración y el acceso por identificador vienen dados.

Implementación de referencia: `DiskImageLoader` (carpetas paralelas
`images/` + `masks/`, emparejadas por `mask_template`). Su lectura es **perezosa**:
`__init__` solo construye el índice de rutas. El pipeline materializa las muestras
en memoria una sola vez (~280 MB para las 100 imágenes), así que el orden de los
bucles no obliga a releer de disco.

---

### 4.2 `preprocessing.Preprocessor` — BLOQUE 1

```python
class Preprocessor(ABC):
    def __init__(self, name: str | None = None, **params): ...
    def apply(self, image: Image) -> Image:   # ← lo único que implementas
    def __call__(self, image) -> Image        # = apply
    def get_params(self) -> dict
    @property
    def id(self) -> str
```

**Contrato**

1. `apply` recibe BGR uint8 `(H, W, 3)` y devuelve **BGR uint8 `(H, W, 3)` con el mismo alto y ancho**. Si trabajas en HSV/Lab/gris, **conviertes de vuelta** antes de devolver.
2. **No modifiques la imagen de entrada** (`image.copy()` si hace falta).
3. Todos los parámetros van en `__init__` y se pasan a `super().__init__(**params)`,
   para que aparezcan en el informe del experimento. Acepta `**kwargs` y pásalos
   también, para que `name` llegue a la clase padre.
4. Única excepción admitida: un preprocesador que redimensione o recorte. Debe dejar el
   tamaño original en `Sample.meta` para que el pipeline revierta la máscara antes de
   evaluar; si no, la comparación con el ground truth falla.

**Composición**: `Chain` aplica N pasos y *es* un `Preprocessor`, así que el pipeline
trata igual «un paso» que «una cadena». La cadena vacía, `Chain([], name="baseline")`,
es el **baseline obligatorio** de todo experimento.

**Ficheros del bloque**

```
preprocessing/
├── base.py                     Preprocessor (clase padre) + Chain
├── gaussian.py                 FiltroGaussiano          (pendiente)
├── bilateral.py                FiltroBilateral          (pendiente)
├── clahe.py                    ClaheLuminancia          (pendiente)
├── chromatic_normalization.py  NormalizacionCromatica   (pendiente)
├── percentile_stretch.py       EstiramientoPercentiles  (pendiente)
├── luminance_opening.py        AperturaLuminancia       (pendiente)
├── dog_sharpening.py           RealceDoG                (pendiente)
└── EJEMPLO_preprocesador.py    plantilla — no forma parte del sistema
```

Cada preprocesador es independiente, en su propio fichero; las combinaciones se montan con `Chain` en los
experimentos de `main.py`.

---

### 4.3 `segmentation.Segmenter` — BLOQUE 2

```python
class Segmenter(ABC):
    requires_fit: bool = False
    def __init__(self, refiner=None, name: str | None = None, **params): ...
    def segment(self, image: Image) -> Mask:    # ← lo único obligatorio
    def fit(self, samples: Iterable[Sample]) -> Segmenter   # opcional
    def predict(self, image) -> Mask            # segment + refiner (lo llama el pipeline)
    def get_params(self) -> dict                # incluye los del refiner
    @property
    def id(self) -> str
```

**Contrato**

1. `segment` recibe la imagen **ya preprocesada** y devuelve una máscara **bool `(H, W)`**
   con el mismo tamaño. Nada de `uint8`, nada de `{0,255}`.
2. `True` = manzana, siempre. Si tu método produce el fondo, inviértelo tú.
3. **No modifiques la imagen de entrada.**
4. Si el método necesita estimar algo a partir de datos (umbrales, centroides,
   covarianzas), se hace en `fit` y se declara `requires_fit = True`. El pipeline llama
   a `fit` sobre una **copia nueva** del segmentador en cada fold, con las muestras de
   `train` **ya preprocesadas** por el preprocesador de la combinación. Nunca con `test`.
5. El refinado morfológico **no va dentro de `segment`**: se pasa aparte como
   `refiner`, para poder medir cuánto aporta.
6. Solo técnicas vistas en la asignatura (restricción del enunciado).

**Ficheros del bloque**

```
segmentation/
├── base.py              Segmenter + MaskRefiner (clases padre, comunes al bloque)
├── segmenters/          imagen -> máscara
│   ├── threshold.py         UmbralFijo, Otsu (canal a* de Lab)
│   ├── threshold_hsv.py     UmbralHSV (rangos HSV; máscara candidata del resto)
│   ├── kmeans.py            KMeansLab
│   ├── region_growing.py    CrecimientoRegiones
│   ├── watershed.py         WatershedHSV
│   ├── mean_shift.py        MeanShiftLab
│   └── EJEMPLO_segmentador.py   plantilla — no forma parte del sistema
└── refiners/            máscara -> máscara (postprocesado), uno por fichero
    ├── opening.py               AperturaMascara      (pendiente)
    ├── closing.py               CierreMascara        (pendiente)
    ├── area_filter.py           FiltroArea           (pendiente)
    ├── shape_filter.py          FiltroForma          (pendiente)
    ├── distance_watershed.py    SeparacionWatershed  (pendiente)
    ├── hough_circles.py         ReconstruccionHough  (pendiente)
    └── EJEMPLO_refinador.py     plantilla — no forma parte del sistema
```

En `segmentation/` solo queda lo común a segmentadores y refinadores (`base.py`).
Lo que comparten únicamente los segmentadores entre sí (p. ej. `UmbralHSV` como
máscara candidata, o las funciones de vecindad de `region_growing`) vive dentro de
`segmenters/`. Los segmentadores nuevos van en módulos nuevos de `segmenters/`,
agrupados por familia.

**Refinado de máscara** — `segmentation.MaskRefiner`

```python
class MaskRefiner(ABC):
    def apply(self, mask: Mask) -> Mask      # bool (H,W) -> bool (H,W)
    def __call__(self, mask) -> Mask
```

Los refinadores concretos (morfología, relleno de huecos, filtrado por área o por
forma, separación de objetos en contacto…) los implementa el equipo con la misma
mecánica, en módulos de `segmentation/refiners/`. Si hacen falta varios pasos, se
escribe un refinador que los haga todos. Plantilla: `refiners/EJEMPLO_refinador.py`.

---

### 4.4 `evaluation.Metric` — BLOQUE 3

```python
class Metric(ABC):
    higher_is_better: bool = True
    def __init__(self, name: str | None = None, **params): ...
    def compute(self, pred: Mask, gt: Mask) -> float:   # ← lo único obligatorio
    def __call__(self, pred, gt) -> float               # valida formas y llama a compute
    def aggregate(self, values: Sequence[float]) -> float   # media por defecto
    def get_params(self) -> dict
```

**Contrato**

1. `compute` devuelve **un único `float` por imagen**. Si la métrica no es promediable
   por imagen, sobrescribe `aggregate`.
2. `higher_is_better = False` en las métricas de error; el reporting ordena las tablas
   a partir de ese atributo.
3. Las máscaras vacías se tratan según la fórmula y la convención de cada métrica.
   FPR devuelve `NaN` si la referencia no tiene fondo y Hausdorff si alguna máscara
   está vacía. El evaluador excluye esos valores de las medias.
4. Usa `base.confusion(pred, gt)` para contar TP/FP/FN/TN: una sola implementación para
   que todas las métricas cuenten lo mismo.

**Ficheros del bloque**

| Fichero | Contenido |
|---|---|
| `base.py` | `Metric` (clase padre) + `confusion()` (TP/FP/FN/TN por píxel) + `confusion_objetos()` (emparejamiento de regiones por IoU) |
| `pixel_metrics.py` | `Accuracy`, `Precision`, `Recall`, `FPR`, `IoU` |
| `object_metrics.py` | `ObjectPrecision`, `ObjectRecall`, `ObjectF1`, `PanopticQuality`, `CountError` |
| `distance_metrics.py` | `Hausdorff` (normalizada por la diagonal) |
| `evaluator.py` | `Evaluator`: métricas × predicciones → filas de la tabla larga, y resumen con valor global para las métricas por objetos |

Cada métrica fija su `name` como atributo de clase (`name = "iou"`): es su id en la
tabla larga, y el `Evaluator` reconoce las métricas por objetos por ese nombre.
Las dos métricas principales son **IoU** (solapamiento por píxel) y **Object F1 global**
(detección de regiones), declaradas en `METRICAS_PRINCIPALES` al principio de `main.py`.
La selección automática usa por defecto su **media armónica**:
`H = 2 * IoU * Object F1 global / (IoU + Object F1 global)`, con `H = 0` si ambas son cero.
Se usan los valores sin redondear. En caso de empate, gana el mayor mínimo entre ambas
métricas y, si persiste, se ordena por los identificadores de la combinación.
Para cambiar el criterio (de la búsqueda con Optuna y de la comparación final), edita
`CRITERIO_SELECCION` en `main.py`:
`"iou"` usa el IoU medio entre folds, `"object_f1"` el F1 global de los recuentos
acumulados y `"media_armonica"` combina ambos. Se mantienen las once métricas y las
tres clasificaciones, independientemente del criterio elegido.
FPR, CountError y Hausdorff se minimizan; las demás métricas se maximizan.
Accuracy se informa, pero no se usa para elegir: el fondo domina la imagen.

El pipeline produce la **tabla larga**, formato canónico de resultados del proyecto:

| fold | split | sample_id | preprocessor_id | segmenter_id | metric | value | runtime_s |
|---|---|---|---|---|---|---|---|
| `2` | `val` | `img_014` | `baseline` | `watershed_hsv_f04` | `iou` | `0.812` | `0.041` |

Todo lo demás (resúmenes, ranking, gráficos) se **deriva** de esa tabla.

`split` vale `val` o `test`; `fold` es el índice del fold de validación cruzada, y
queda vacío en la pasada final sobre `test`, que no pertenece a ninguno. Al comparar
configuraciones, la desviación que se reporta es la que hay **entre folds**, no entre
imágenes: son números distintos y solo el primero dice si una configuración es
estable (`reporting.tabla_cv`).

En la comparación final se calculan las once métricas. `reporting.clasificaciones_cv`
devuelve tres tablas completas: por IoU medio entre folds, por Object F1 global y por
media armónica. La consola muestra los diez primeros de cada tabla.
Las tablas conservan las medias y desviaciones entre folds y añaden los totales TP, FP y FN
por objeto y Precision, Recall y F1 globales. Los recuentos se toman una vez por imagen de
validación (de las filas `object_f1`), aunque se repitan en otras filas del CSV. Los valores
globales se calculan sobre esos totales, no promediando imágenes ni folds.

---

## 5. Cómo se añade un método nuevo

Dos pasos, sin tocar el pipeline ni el código de nadie:

```python
# 1. src/apple_seg/segmentation/segmenters/umbral_color.py
class UmbralHSV(Segmenter):
    def __init__(self, h=(0, 20), **kwargs):
        super().__init__(h=h, **kwargs)
        self.h = h
    def segment(self, image):
        ...  # devuelve máscara bool (H, W)
```

```python
# 2. main.py: importarlo y añadirlo a la lista de un experimento
from apple_seg.segmentation.segmenters.umbral_color import UmbralHSV

def experimento_color():
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [UmbralHSV(h=(0, 20)), UmbralHSV(h=(0, 30), name="hsv_ancho")],
        "metricas": [IoU()],
    }

EXPERIMENTOS = {"ejemplo": experimento_ejemplo, "color": experimento_color}
```

Una errata en un parámetro (`UmbralHSV(hh=...)`) falla al construir el objeto, antes
de lanzar nada.

---

## 6. El pipeline (objetivo final)

`apple_seg.pipeline` tiene **dos funciones, una por fase de la metodología**:

1. **`cross_validate(nombre, preprocesadores, segmentadores, metricas)`** — para cada
   fold de `configs/folds.json` y cada una de las **M × N** combinaciones (o, con
   `pares=`, de una lista de parejas concretas): copia el segmentador, lo ajusta
   (`fit`) sobre el `train` del fold ya preprocesado, y evalúa las **K** métricas sobre
   su `val`. Sirve para **elegir**. No toca `test`.
2. **`final_test(nombre, preprocesador, segmentador, metricas)`** — la combinación
   elegida se reajusta sobre `dev` entero y se mide **una sola vez** sobre `test`.

Que sean dos funciones separadas hace imposible mirar `test` por accidente mientras se
compara.

**Búsqueda de hiperparámetros** (`apple_seg.optimizacion`, Optuna). Cada método de
segmentación tiene su propio estudio, que busca **a la vez** el preprocesado, los
parámetros del método (umbrales incluidos) y el refinado, con los espacios de búsqueda
definidos en `main.py`. Optimiza `CRITERIO_SELECCION` con la misma validación cruzada,
calculando solo las métricas del criterio para ir rápido; los intentos claramente
peores se podan tras cada fold. Los estudios se guardan en `results/optuna/estudios.db`
y se pueden interrumpir y reanudar. Después, `comparar` reevalúa los mejores intentos
de cada método con `cross_validate` y las once métricas, y elige el ganador.

Garantías que no deben romperse al implementarlo:

- **Determinismo**: mismos componentes y mismas particiones → mismos resultados.
- **Aislamiento entre folds**: el segmentador se copia (`copy.deepcopy`) antes de cada
  ajuste; reutilizar la instancia arrastra los parámetros del fold anterior.
- **Ajuste en el espacio correcto**: `fit` ve las imágenes ya preprocesadas por el
  preprocesador de su combinación, igual que `segment`.
- **Aislamiento entre combinaciones**: si una falla, se registra el error y el resto
  continúa.
- **Trazabilidad**: cada run guarda `params.json` con el id y los parámetros de cada
  componente; junto con `main.py` versionado en git, reproduce el experimento.

Salida de un run:

```
results/runs/<nombre>/
├── metrics.csv             tabla larga (una fila por muestra × combinación × métrica)
├── params.json             componentes, parámetros, fecha y particiones usadas
└── figuras y tablas        las que genere reporting a partir de metrics.csv
```

Convención de color del mapa de errores, igual en todas las figuras:
**verde = TP**, **rojo = FP** (falsa alarma), **azul = FN** (fruto perdido).

---

## 7. Uso

```bash
# 1. Entorno
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install pytest

# 2. Datos: copiar imágenes y máscaras en data/raw/ (ver data/README.md)

# 3. Partición dev/test y folds (una sola vez, se versionan los JSON resultantes)
python scripts/make_split.py

# 4. Exploración del dataset (histogramas de color → rangos iniciales de umbrales)
python scripts/explore_dataset.py

# 5. Búsqueda de hiperparámetros con Optuna: un estudio por método (horas; reanudable).
#    Mira solo val dentro de dev. Interrumpir y relanzar el mismo comando continúa.
python main.py optimizar                        # 300 intentos por método, los 7 métodos
python main.py optimizar --metodos hsv kmeans --intentos 500

# 6. Comparación final: los mejores intentos de cada método, con las 11 métricas.
#    Imprime las tres clasificaciones y guarda el ganador en results/runs/comparacion/.
python main.py comparar

# 7. Medida final, UNA vez, con el ganador (se niega a repetirse sin --forzar)
python main.py test

# Pruebas rápidas: --limit N usa N imágenes por partición, en estudios y carpetas aparte
python main.py optimizar --limit 2 --intentos 5 && python main.py comparar --limit 2
python main.py ejemplo --limit 2   # prueba de humo de la infraestructura

# 8. Pruebas (incluye la verificación automática de este contrato)
pytest
```

Desde un notebook: `from main import main; main(["comparar", "--limit", "2"])`.

Para ver el resumen de IoU de la comparación desde un notebook:

```python
import pandas as pd
from apple_seg.reporting import tabla_cv
from apple_seg.evaluation.pixel_metrics import IoU
tabla_cv(pd.read_csv("results/runs/comparacion/metrics.csv"), metrica_principal=IoU())
```

---

## 8. Reglas de trabajo en equipo

1. **Un bloque, una persona** (o pareja). El contrato permite trabajar en paralelo sin
   bloquearse: basta con que las firmas de las clases padre no cambien.
2. **Cambiar una clase padre se acuerda entre todos** y se actualiza este README en el
   mismo commit. Añadir implementaciones nuevas no requiere acuerdo alguno.
3. **Nunca se ajustan parámetros mirando `test`.** Para eso está `dev`, y dentro de
   `dev`, los folds de validación cruzada: se compara por `val`, y `test` se mira
   una única vez, al final, con la configuración ya cerrada.
4. **Todo resultado que vaya a la memoria sale de un run guardado en `results/runs/`**,
   con su `params.json`. Nada de números copiados de una ejecución a mano en un notebook.
5. Los notebooks son para explorar y depurar; el código que acaba funcionando **se mueve
   a `src/`**.
6. Antes de cada commit: `pytest` en verde. `test_contracts.py` recorre todas las
   subclases de cada clase padre y comprueba automáticamente las reglas de las
   secciones 4.2–4.4.

---

## 9. Estado de implementación

Los contratos y las implementaciones de preprocesado, segmentación, refinado y evaluación
están disponibles. Los ficheros `EJEMPLO_*` sirven de plantilla.

| Pieza | Contrato | Implementación |
|---|---|---|
| `core/types.py` | ✅ | ✅ |
| `data` | ✅ | ✅ `DiskImageLoader`, `AppleDataset`, splits y folds (falta probar con las imágenes reales) |
| `scripts/make_split.py` | ✅ | ✅ |
| `preprocessing` | ✅ | ✅ `Chain` y los 7 preprocesadores |
| `segmentation` | ✅ | ✅ 7 segmentadores, `RefinerChain` y 6 refinadores |
| `evaluation` | ✅ | ✅ 11 métricas + `Evaluator` |
| `pipeline.py` | ✅ | ✅ `cross_validate` (producto o parejas) y `final_test` |
| `optimizacion.py` | ✅ | ✅ estudios de Optuna reanudables, con poda |
| `reporting.py` | ✅ | ✅ `tabla_cv` y 3 clasificaciones · ⬜ otras tablas y figuras |
| `main.py` | ✅ | ✅ espacios de búsqueda de los 7 métodos y comandos `optimizar`, `comparar`, `test` |

Todo el flujo está listo para ejecutarse. Quedan pendientes las figuras de
`reporting.py` y adaptar el notebook de resultados a la comparación final.
