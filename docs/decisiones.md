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
