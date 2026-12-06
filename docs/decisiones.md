# Registro de decisiones de diseño

Bitácora corta de las decisiones no evidentes y su porqué. Sirve para redactar la
memoria sin tener que reconstruir a posteriori por qué se hizo cada cosa.

Formato: una entrada por decisión.

---

### AAAA-MM-DD — Título de la decisión

- **Contexto:** qué problema se observó (con evidencia: imagen, métrica, run).
- **Alternativas consideradas:**
- **Decisión:**
- **Consecuencia medida:** cómo cambió la métrica principal, en qué run.

---

### 2026-11-17 — Arquitectura en tres bloques intercambiables

- **Contexto:** el proyecto requiere comparar varias técnicas de preprocesado y
  segmentación; hacerlo con scripts independientes impide comparar de forma justa.
- **Decisión:** tres bloques con clase padre y registro por nombre, combinables desde
  un YAML, con una tabla larga de métricas como único formato de resultados.
- **Consecuencia esperada:** cualquier método nuevo entra en todas las comparativas sin
  tocar código ajeno; todo número de la memoria es reproducible desde un `config.yaml`.

---

### 2026-11-22 — Lectura perezosa en DiskImageLoader

- **Contexto:** el dataset son 100 imágenes de 720x1280. El runner recorre
  M preprocesadores x N segmentadores x todas las imágenes.
- **Alternativas consideradas:** (a) cargar todo en `__init__`; (b) caché LRU
  en el loader; (c) lectura perezosa y bucle de combinaciones dentro del bucle
  de imágenes.
- **Decisión:** (c). `__init__` construye solo el índice de rutas.
- **Consecuencia:** el runner DEBE recorrer las combinaciones dentro del bucle
  de imágenes. Si se invierten los bucles, cada imagen se decodifica M x N
  veces (30 lecturas por imagen con 5x6 combinaciones).

---

### 2026-11-22 — Orden determinista de las muestras

- **Contexto:** los splits dev/test se generan a partir del orden en que el
  loader descubre los ficheros.
- **Decisión:** `sorted()` sobre el resultado de `glob`.
- **Consecuencia:** sin él, el orden depende del sistema de ficheros y la
  partición cambia entre máquinas, invalidando la comparación de resultados.
  No es un detalle estético: no quitar.

---

### 2026-11-22 — Emparejado imagen-máscara por plantilla

- **Contexto:** las máscaras de este dataset se llaman igual que su imagen
  (`img_000.png` / `img_000.png`), pero otro conjunto podría usar
  `img_000_mask.png`.
- **Decisión:** `mask_template` configurable en el YAML (`"{stem}.png"` por
  defecto) y validación al construir el loader: si faltan máscaras, un único
  error que nombra la plantilla en uso.
- **Consecuencia:** cambiar de convención de nombrado no toca código, y un
  `mask_template` mal puesto se detecta al arrancar y no a mitad de un barrido.

---

### 2026-11-22 — keep_instances desactivado por defecto

- **Contexto:** las máscaras son PNG de 8 bits en escala de grises. Está sin
  comprobar si codifican una etiqueta por manzana o todas con el mismo valor.
- **Decisión:** `keep_instances=False`; cuando está activo, conserva el mapa
  de etiquetas original en `meta["instances"]`.
- **Pendiente:** verificar los valores únicos de las máscaras. Si hay una
  etiqueta por fruto, las métricas a nivel de objeto necesitan ese mapa:
  derivar instancias por componentes conexas fusiona manzanas en contacto e
  introduce el error en el propio ground truth.

---

### 2026-11-22 — index_of / get_by_id en el contrato de ImageLoader

- **Contexto:** los splits se guardan por identificador de muestra, no por
  índice, para que sigan siendo válidos al añadir imágenes. El runner necesita
  recuperar las muestras de un split a partir de esos identificadores.
- **Alternativas consideradas:** que cada consumidor se monte su propio
  diccionario `id -> índice`; ponerlo en `AppleDataset`; ponerlo en la clase
  padre `ImageLoader`.
- **Decisión:** en la clase padre, implementado sobre `sample_ids()`, igual
  que `__iter__`. Amplía el contrato documentado en el README (sección 4.1).
- **Consecuencia:** cualquier loader futuro los hereda sin escribir código, y
  el mapa `id -> índice` existe en un único sitio.

---

### 2026-11-24 — Muestreo por bloques contiguos en el split dev/test

- **Contexto:** al inspeccionar el dataset (`img_000`, `img_001`, `img_050`,
  `img_099`) se comprueba que las 100 imágenes son fotogramas de un único vídeo
  vertical 720x1280 grabado recorriendo la misma fila del huerto, con la misma
  luz y la misma sesión. Fotogramas con índices cercanos muestran **las mismas
  manzanas** desde un ángulo ligeramente distinto.
- **Alternativas consideradas:** (a) reparto aleatorio por fotograma; (b) corte
  simple, el primer 30% del recorrido a `dev` y el resto a `test`; (c) partir la
  secuencia en bloques contiguos, barajar los bloques con la semilla y asignar
  bloques enteros.
- **Decisión:** (c). `random_split` en `src/apple_seg/data/splits.py` reparte
  bloques contiguos de fotogramas, no fotogramas sueltos.
- **Consecuencia:** (a) queda descartada porque produce fuga de datos: se
  ajustaría el umbral sobre unas manzanas y se "evaluaría" sobre esas mismas
  manzanas desplazadas unos centímetros, inflando las métricas de `test` sin que
  el número signifique nada. (b) elimina la fuga pero deja `dev` y `test` en
  zonas distintas del huerto, que no son comparables. Con (c) ninguna manzana
  aparece a los dos lados y ambos subconjuntos cubren todo el recorrido.

---

### 2026-11-24 — dev_ratio por defecto 0.2

- **Contexto:** `src/apple_seg/data/splits.py` tenía 0.3 por defecto, heredado
  de la convención habitual y no de un razonamiento sobre este dataset.
- **Decisión:** bajarlo a 0.2, es decir 20 imágenes de ajuste y 80 de test.
- **Consecuencia:** los métodos clásicos de este proyecto ajustan tres o cuatro
  parámetros (umbrales, radios morfológicos); 20 imágenes bastan de sobra para
  elegirlos, y las 80 restantes dan una media de métricas más estable para la
  memoria. El valor sigue siendo configurable desde `configs/default.yaml`, pero
  el número que se reporte debe justificarse, no heredarse.
- **Revisión (2026-11-24, mismo día):** al adoptar validación cruzada (entrada
  siguiente) el reparto se invierte. `dev` pasa a ser el conjunto GRANDE porque
  dentro de él se abren los folds: con 20 imágenes, 4 folds dejarían 5 imágenes
  de validación cada uno y la media de 5 imágenes no mide nada. Queda
  `dev_ratio = 0.8` (80 de ajuste, 20 reservadas para test), y el 0.2 original
  pasa a ser, de hecho, la fracción de test.

---

### 2026-11-24 — El JSON del split es plano

- **Contexto:** `save_split` podría guardar metadatos de generación (semilla,
  ratio, fecha, número de muestras) junto a la partición.
- **Alternativas consideradas:** (a) anidar, `{"meta": {...}, "splits": {...}}`;
  (b) fichero plano `{"dev": [...], "test": [...]}`.
- **Decisión:** (b). `load_split` devuelve exactamente lo que
  `AppleDataset.apply_split` espera consumir.
- **Consecuencia:** anidar obligaría a `load_split` a desenvolver el bloque
  correcto y, si no lo hiciera, `apply_split` intentaría crear una vista llamada
  "meta". La trazabilidad de la generación no se pierde: la semilla y el ratio
  quedan en `configs/default.yaml` y el fichero se versiona en git, que ya
  registra cuándo se creó.

---

### 2026-11-24 — Validación cruzada por bloques dentro de `dev`

- **Contexto:** con un único split dev/test, cada configuración produce un solo
  número por métrica y no hay forma de saber si gana de verdad o por el reparto
  concreto de imágenes que tocó.
- **Alternativas consideradas:** (a) split simple dev/test; (b) k-fold sobre el
  dataset entero; (c) k-fold **dentro de `dev`**, con `test` reservado y mirado
  una sola vez al final.
- **Decisión:** (c), con k=4 y bloques de 5 fotogramas (`block_kfold` en
  `src/apple_seg/data/splits.py`). Los folds se guardan en `configs/folds.json`,
  separados de `configs/split.json`. Los hiperparámetros se eligen por la media
  ± desviación entre folds medida sobre `val`.
- **Consecuencias:**
  - La tabla larga gana dos columnas, `fold` y `split`, y con ellas cambia el
    contrato del README (sección 4.4). `Evaluator.summarize_cv` agrega en dos
    etapas: primero las imágenes de cada fold, luego los k folds. La desviación
    que se reporta es la de entre folds, no la de entre imágenes: la primera
    mide estabilidad de la configuración, la segunda solo lo distintas que son
    las fotos.
  - Los folds se reparten por bloques contiguos, por el mismo motivo que el
    split dev/test: separar fotogramas vecinos entre `train` y `val` es fuga de
    datos.
  - `configs/folds.json` es una LISTA, no un objeto plano, porque el índice es
    el número de fold. Es la excepción consciente a la entrada "El JSON del
    split es plano", que sigue aplicando a `split.json`.
  - **Los segmentadores se reconstruyen en cada fold** (`_build_components` en
    `pipeline/runner.py`). Un segmentador con `requires_fit` guarda los
    parámetros ajustados dentro del objeto; reutilizar la instancia haría que el
    fold siguiente arrancase con información del anterior, sin que nada falle ni
    avise.
- **Coste:** multiplica el cómputo por k, irrelevante aquí (100 imágenes con
  técnicas clásicas). Lo que se gana no son mejores hiperparámetros, sino poder
  afirmar que una diferencia entre configuraciones es real y no ruido.

---

### 2026-12-01 — Simplificación de la infraestructura: experimentos en Python

- **Contexto:** la primera arquitectura definía cada experimento en un YAML y lo
  traducía a objetos con un registro de componentes, un `config.py` con herencia
  entre ficheros (`extends`) y una CLI. Para un equipo de tres personas que
  escriben Python, con 100 imágenes y la entrega a 8 días, esa maquinaria
  costaba más de lo que aportaba: había que implementar y mantener ~2000
  líneas que no tienen nada de visión por computador.
- **Alternativas consideradas:** (a) mantener la arquitectura e implementarla
  entera; (b) mantener los tres bloques con sus clases padre y sustituir la
  configuración declarativa por código Python.
- **Decisión:** (b). Un experimento es una función de `main.py` que devuelve
  listas de objetos; `pipeline.cross_validate` y `pipeline.final_test` los
  reciben directamente. Se eliminan el registro, `config.py`, los YAML, la CLI,
  `io_utils`, `logging_utils`, `grid`, `results`, `Evaluator`,
  `RefinementChain` y el paquete `reporting/` (que pasa a ser un módulo).
- **Consecuencias:**
  - El dinamismo se conserva: M preprocesadores x N segmentadores x K métricas
    siguen siendo tres listas. Lo que desaparece es la traducción de texto a
    objetos.
  - Una errata en un parámetro la detecta Python al construir el objeto
    (`TypeError`), en vez de tener que validar claves del YAML a mano.
  - Los identificadores ya no salen del registro: cada clase padre acepta un
    `name` opcional y, si no se da, genera uno a partir de la clase y sus
    parámetros. Dos configuraciones del mismo método no se confunden nunca.
  - La trazabilidad pasa del `config.yaml` de cada run a un `params.json` con
    el id y los parámetros de cada componente, más `main.py` versionado en git.
  - **Corrige un error del diseño anterior:** el runner ajustaba cada
    segmentador una sola vez sobre las imágenes ORIGINALES y luego lo aplicaba
    sobre imágenes PREPROCESADAS; con un preprocesado que cambie el color, el
    segmentador aprendía en un espacio y segmentaba en otro. Ahora el ajuste es
    por combinación y sobre las imágenes ya preprocesadas.
  - La copia del segmentador antes de cada ajuste (`copy.deepcopy`) sustituye
    a la reconstrucción desde la configuración como protección frente a la
    fuga de estado entre folds.
  - El pipeline carga las 100 muestras a memoria una vez (~280 MB). El loader
    sigue siendo perezoso, pero la consecuencia de la entrada "Lectura perezosa
    en DiskImageLoader" (recorrer las combinaciones dentro del bucle de
    imágenes) deja de aplicar.
- **Entradas anteriores afectadas:** las menciones a `configs/default.yaml`,
  `pipeline/runner.py`, `_build_components` y `Evaluator.summarize_cv` de las
  entradas del 2026-11-17 y 2026-11-24 quedan superadas por esta. Las
  decisiones de fondo (bloques intercambiables, tabla larga, partición y folds
  por bloques, agregación en dos etapas) se mantienen; solo cambia dónde viven:
  los valores de la partición son los argumentos por defecto de
  `scripts/make_split.py`, y la agregación entre folds está en
  `reporting.tabla_cv`.

---

### 2026-12-01 — Integración de los segmentadores y métricas de develop

- **Contexto:** a `develop` llegaron seis familias de segmentadores, trece
  métricas y un `Evaluator` implementado, escritos contra el registro y los
  YAML que la entrada anterior elimina.
- **Decisión:** adaptarlos a la arquitectura simplificada sin cambiar su
  comportamiento:
  - Se quitan los decoradores `@SEGMENTERS.register` / `@METRICS.register`.
  - Cada métrica conserva su nombre de registro como atributo de clase
    (`name = "iou"`). Las clases padre aceptan ahora `name` tanto en la clase
    como en el constructor.
  - **Se recupera `Evaluator`**, que la simplificación había eliminado cuando
    era un esqueleto. Implementa la agregación global de las métricas por
    objetos y reconoce esas métricas por su nombre (`"object_precision"`...):
    si los ids hubieran pasado a ser el nombre de la clase, esa agregación
    habría dejado de funcionar sin dar error. `pipeline._evaluar` delega en él.
  - Los seis YAML de `configs/experiments/` pasan a ser funciones de
    `main.py` con los mismos ids. Sus comentarios, con los resultados de las
    comparaciones por fold, se copian literalmente en los docstrings.
  - Los tests construyen las clases directamente en vez de usar
    `SEGMENTERS.create`. Los 42 tests de segmentación pasan igual que en
    `develop`.
- **Pendiente — decisión del equipo** (resuelto el 2026-12-05, ver entrada
  siguiente): conviven dos esquemas de partición.
  - `configs/folds_manzanas.json`: 5 folds de imágenes consecutivas sobre las
    100 imágenes, y un "test externo" reservado para el final. Con él se
    hicieron todas las comparaciones de `main.py`.
  - `configs/split.json` + `configs/folds.json` (generados por
    `scripts/make_split.py`): 80 imágenes de dev con 4 folds por bloques
    barajados y 20 de test sacadas de las mismas 100.

  `pipeline.py` apunta hoy al segundo (`FOLDS_PATH`). Si existe un conjunto de
  test externo de verdad (aparte de las 100 imágenes), el primer esquema
  aprovecha más datos para ajustar; si no, el segundo es el que reserva un
  test. Hay que elegir uno y dejar el otro fuera, o los resultados de la
  memoria saldrán de particiones distintas.

---

### 2026-12-05 — Partición definitiva: dev/test interno sobre las 100 imágenes

- **Contexto:** existe un test externo, pero no se puede usar hasta el día de la
  evaluación. La memoria se entrega antes, así que necesita una estimación de
  generalización que no dependa de él.
- **Alternativas consideradas:** (a) `configs/folds_manzanas.json`: 5 folds
  sobre las 100 imágenes, sin test interno; (b) `configs/split.json` +
  `configs/folds.json`: 80 imágenes de dev con 4 folds por bloques y 20 de
  test interno.
- **Decisión:** (b). Se elimina `configs/folds_manzanas.json`.
- **Motivo:** con (a), el único número disponible para la memoria sería el de
  validación cruzada, que está sesgado al alza porque es el mismo con el que se
  eligieron los parámetros (p. ej., la mejor de 1.008 combinaciones HSV). Con
  (b), las 20 imágenes de test interno dan una estimación sin ese sesgo antes de
  la evaluación, y el test externo la confirma después.
- **Consecuencia — recalibración:** los parámetros elegidos hasta ahora (rangos
  HSV calibrados, K y apoyo de K-means, fracción de Watershed, tolerancia de
  crecimiento de regiones, radios y apoyo de Mean Shift) se calibraron con las
  100 imágenes, incluidas las 20 que ahora son test interno
  (`img_000..004`, `img_015..019`, `img_035..044`). Medirlos sobre ellas daría
  un resultado contaminado. Se recalibran solo con las 80 de dev, usando los 4
  folds de `configs/folds.json`, en el mismo orden en que se hizo la primera
  vez: primero los rangos HSV, de los que dependen los demás métodos. Las
  cifras de los docstrings de `main.py` quedan como históricas hasta entonces.

---

### 2026-12-06 — Experimentos autocontenidos, sin valores de partida

- **Contexto:** `main.py` tenía los experimentos heredados de los YAML del equipo
  (`umbral_hsv`, `kmeans_lab`...), con parámetros elegidos con la partición
  antigua, y la búsqueda por etapas pasaba los ganadores de una etapa a la
  siguiente en constantes copiadas a mano, inicializadas con esos valores.
- **Decisión:** ningún experimento da nada por sentado.
  - Se eliminan los experimentos heredados. Sus cifras se conservan, como
    registro, en `docs/resultados_historicos.md`.
  - Cada etapa explora una rejilla amplia de los hiperparámetros de los métodos
    que introduce, sin centrarla en valores previos (p. ej. HSV: 240
    combinaciones sobre todo el rango plausible).
  - Lo que una etapa hereda de la anterior lo elige ella sola, leyendo sus
    resultados guardados y ordenándolos por IoU entre folds. Se toma la mejor
    variante de cada método distinto, para que los finalistas no sean tres
    variantes del mismo.
  - La selección se niega a usar resultados de una etapa no ejecutada, lanzada
    con `--limit`, o cuya definición cambió después de ejecutarla.
  - Los segmentadores que usan una máscara HSV se prueban con los 3 mejores
    rangos de la etapa HSV, no solo con el primero: el mejor rango para
    umbralizar no tiene por qué ser el mejor como semilla.
  - La antigua `etapa3_ajuste`, que partía de una combinación fijada a mano, se
    sustituye por `etapa4`: cruza automáticamente los finalistas de cada bloque.
- **Limitación pendiente:** los umbrales de los segmentadores se eligen sobre la
  imagen original, así que en la etapa 2 los preprocesados que cambian el color
  salen penalizados. Se resuelve haciendo que los umbrales se aprendan en `fit`
  para cada combinación.

---

### 2026-12-06 — Eliminar Specificity y conservar FPR

- **Contexto:** en una imagen típica, alrededor del 95 % es fondo. Specificity puede
  ser alta aunque la detección de fruta sea deficiente.
- **Decisión:** retirar Specificity, que equivale a `1 - FPR` cuando hay fondo. FPR
  indica directamente qué proporción del fondo se clasifica por error como fruta.

---

### 2026-12-06 — Eliminar Dice y conservar IoU

- **Decisión:** para un mismo par de máscaras, `Dice = 2 * IoU / (1 + IoU)` cuando
  las métricas están definidas. Se conserva IoU porque también interviene en la
  correspondencia entre regiones y en Panoptic Quality.

---

### 2026-12-06 — Accuracy como indicador descriptivo

- **Contexto:** el predominio del fondo permite obtener Accuracy alta incluso sin
  detectar ninguna manzana.
- **Decisión:** se conserva como indicador general, sin utilizarla para seleccionar
  los mejores algoritmos.

---

### 2026-12-06 — IoU y Object F1 global como métricas principales

- **Decisión:** informar de ambas. IoU mide superficie y las regiones grandes aportan
  más píxeles. Object F1 global mide detección y cada región cuenta por igual. Un buen
  solapamiento puede ocultar regiones no detectadas, y detectarlas no garantiza buenos contornos.
- **Alternativas consideradas:** media de posiciones, elegir líderes de ambos rankings,
  frente de Pareto y medias aritmética y armónica de las dos métricas.
- **Pendiente:** acordar el criterio automático definitivo. Por ahora se ordena cada
  métrica por separado, con la misma cobertura de validación, y las etapas eligen por IoU.

---

### 2026-12-06 — Evaluación global por objetos

- **Decisión:** acumular TP, FP y FN una vez por imagen de validación y configuración.
  Así cada región cuenta por igual, con independencia de cuántas haya en su fotografía.
  Precision global = `TP / (TP + FP)`; Recall global = `TP / (TP + FN)`;
  F1 global = `2TP / (2TP + FP + FN)`. Se conserva la convención del evaluador si el
  denominador es cero: 1 si no hay FP ni FN, 0 en otro caso.
- **Consecuencia:** se informan estos valores junto a las medias y desviaciones entre
  folds. Los globales no son promedios por imagen ni por fold y no incluyen test.

---

### 2026-12-06 — Correspondencia entre objetos

- **Decisión:** usar componentes conectados por ocho vecinos y correspondencia uno a
  uno con IoU estrictamente mayor que 0,25 para Object Precision, Recall y F1. Panoptic
  Quality exige IoU estrictamente mayor que 0,5.
- **Limitación:** el umbral 0,25 busca tolerar errores moderados de segmentación; es
  provisional y no se ha optimizado. El emparejamiento voraz puede no maximizar el
  número de correspondencias.

---

### 2026-12-06 — Regiones conectadas como aproximación a manzanas

- **Contexto:** las referencias son máscaras binarias, no anotaciones individuales.
  Algunas regiones contienen varias manzanas unidas.
- **Consecuencia:** separar correctamente dos frutos a simple vista puede penalizarse
  si aparecen unidos en la referencia. No hay verdaderos negativos por objeto porque
  no existe un conjunto definido de candidatos negativos.
- **Decisión:** medir sobre las máscaras originales sin refinarlas.

---

### 2026-12-06 — Hausdorff normalizada

- **Decisión:** dividir la distancia de Hausdorff entre la diagonal de la imagen para
  facilitar su interpretación. Si alguna máscara está vacía, la distancia no está
  definida: se devuelve `NaN` y se excluye ese valor de las medias.

---

### 2026-12-06 — Refinadores de máscaras predichas

- **Decisión:** se han implementado apertura, cierre, filtro por área, filtro por forma,
  separación Watershed y reconstrucción Hough. Solo actúan sobre máscaras predichas.
- **Pendiente:** medir los efectos con los parámetros provisionales antes de optimizar.
  Hay que comprobar si los beneficios compensan la posible pérdida de fruta pequeña,
  la unión o fragmentación de regiones y la incorporación de fondo. No se han medido
  esos efectos en esta modificación.

---

### 2026-12-06 — Media armónica para la selección automática

- **Contexto:** IoU medio entre folds y Object F1 global miden objetivos complementarios
  (superficie y detección de regiones). Ambas métricas están entre 0 y 1.
- **Decisión:** seleccionar por `H = 2 * IoU * F1 / (IoU + F1)` con valores sin redondear.
  Si ambas son cero, `H = 0`. En empate se prefiere el mayor mínimo entre ambas métricas;
  si persiste, se ordena por los identificadores. Se publica también cada ranking individual.
- **Motivo:** la media armónica trata ambas métricas por igual, penaliza más los
  desequilibrios que la media aritmética y no requiere ponderaciones ajustables.
  Es un criterio de selección, no una métrica adicional.
- **Limitaciones:** si una métrica vale cero, el criterio conjunto vale cero. Puede
  descartar configuraciones especializadas que mejorarían con refinadores o preprocesadores.
  Las máscaras binarias no distinguen perfectamente las manzanas individuales, y la búsqueda
  por etapas no garantiza un óptimo global.
- **Consecuencia operativa:** las ejecuciones con `--limit` se guardan aparte; ni estas
  ni las ejecuciones incompletas alimentan la selección. Aún no se han medido resultados
  experimentales con el nuevo criterio.

---

### 2026-12-06 — Búsqueda de hiperparámetros con Optuna, un estudio por método

- **Contexto:** la búsqueda por etapas fijaba un bloque cada vez (segmentador,
  después refinado, después preprocesado) con rejillas fijas, y perdía las
  interacciones entre bloques. Además, los umbrales se elegían sobre la imagen
  original, lo que penalizaba en la etapa 2 a los preprocesados que cambian el
  color. Medido el coste real (de ~1,6 s por intento con el umbral HSV a ~13 s
  con Mean Shift), una búsqueda conjunta es viable en unas horas.
- **Alternativas consideradas:** (a) mantener las etapas con las rejillas
  recortadas por el notebook de exploración; (b) Optuna sustituyendo solo las
  rejillas dentro de cada etapa; (c) Optuna sustituyendo las etapas: un estudio
  por método que busca a la vez preprocesado, parámetros del método y refinado;
  (d) un único estudio conjunto con el método como parámetro más.
- **Decisión:** (c). Un estudio conjunto (d) concentraría casi todos los intentos
  en el método que va ganando y dejaría mal ajustados a los demás, y la memoria
  necesita comparar cada método con sus mejores hiperparámetros. El flujo queda
  en tres comandos: `optimizar` (estudios), `comparar` (los mejores de cada
  método, con las once métricas) y `test` (una sola vez).
- **Consecuencias:**
  - Los umbrales se buscan junto con el preprocesado, así que cada preprocesado
    recibe los suyos: desaparece la limitación de la etapa 2 sin implementar
    `fit` en los segmentadores.
  - Los rangos de búsqueda salen del notebook de exploración, con holgura. Se
    incluyen también las opciones que la exploración vio peores (normalización
    cromática, estiramiento, `FiltroForma`, a\* frente a b\*), porque Optuna
    aprende a evitarlas en pocos intentos; quedan fuera Hough y la separación por
    Watershed, inútiles y lentas.
  - Se añade el canal b\* (`canal="b"`) a `UmbralFijo` y `Otsu`: la exploración
    encontró que un umbral sobre b\* iguala a la caja HSV, y sin él la búsqueda no
    podía probarlo. El valor por defecto sigue siendo a\*.
  - Durante la búsqueda solo se calculan las métricas del criterio; los mejores
    intentos se reevalúan con las once en `comparar`, con las mismas definiciones
    que `reporting.clasificaciones_cv`.
  - **Riesgo conocido:** cuantos más intentos, más optimista sale la cifra de
    validación cruzada del ganador (se elige el máximo entre cientos). El test
    interno, ejecutado una sola vez, es la estimación honesta; `test` se niega a
    repetirse sin `--forzar`.
  - Se retiran los experimentos por etapas de `main.py` y la parte de
    `tests/test_pipeline.py` que probaba su selección (`_ranking`); se sustituye
    por la comprobación equivalente sobre `clasificaciones_cv`, que es lo que usa
    `comparar` para elegir.
  - Se implementa `pipeline.final_test`, y `cross_validate` acepta una lista de
    parejas (preprocesador, segmentador) además del producto cartesiano.
