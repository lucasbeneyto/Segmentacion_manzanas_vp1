# Resultados históricos de segmentación

Comparaciones que hizo el equipo antes de fijar la metodología actual. Estaban
en los YAML de `configs/experiments/` y después en los docstrings de los
experimentos de `main.py`; aquí se conservan **literalmente** como registro.

> **No son resultados válidos del proyecto.** Se obtuvieron con una partición
> ya eliminada (`configs/folds_manzanas.json`: 5 folds sobre las 100 imágenes),
> que incluía las 20 imágenes que hoy son test interno, y los parámetros se
> eligieron mirándolas. Los experimentos actuales (`etapa0_hsv` ... `etapa4`
> en `main.py`) no parten de ningún valor de aquí: exploran sus rejillas y
> eligen solo con las 80 imágenes de dev. Ver `docs/decisiones.md`, entradas
> 2026-12-05 y 2026-12-06.

Sirven para la memoria (qué se exploró y por qué se rehízo) y como orientación
de qué zonas de cada parámetro son claramente malas.

En el código de abajo, `RANGOS_HSV_CALIBRADO` es el mejor rango de la rejilla
HSV de 1.008 combinaciones, que usaban como máscara candidata K-means,
Watershed, crecimiento de regiones y Mean Shift:

```python
RANGOS_HSV_CALIBRADO = [
    [[0, 130, 180], [32, 255, 255]],
    [[160, 130, 180], [179, 255, 255]],
]
```

## Umbral HSV

```text
Umbral HSV: configuración inicial frente a la calibrada.

# Experimento con imagen original y sin refinado.
# Selección de rangos con las 100 imágenes de dataset_manzanas.zip.
# Partición compartida: configs/folds_manzanas.json. Cada fold contiene un bloque
# de IDs consecutivos. El ZIP no identifica árboles ni secuencias de captura.
# El test externo se reserva para la evaluación final.
#
# Cuadrícula de 1.008 combinaciones, producto cartesiano de estos límites:
#   H máximo del primer rango: 24, 28, 32, 36, 40, 44
#   H mínimo del segundo rango: 160, 165, 170, 175
#   S mínimo de ambos rangos: 50, 70, 90, 110, 130, 150
#   V mínimo de ambos rangos: 60, 80, 100, 120, 140, 160, 180
# Criterio: IoU medio por imagen dentro de cada fold y media de los cinco folds
# con el mismo peso. En empate se conserva la primera combinación en ese orden.
#
# IoU por fold, con los rangos fijos:
#   Inicial:   0.17865, 0.24785, 0.21625, 0.04787, 0.01791 (media 0.14171)
#   Elegido:   0.43723, 0.33296, 0.40667, 0.21622, 0.22137 (media 0.32289)
# El resultado coincide con los límites de la calibración preliminar.
# Seleccionar en cuatro folds y medir en el restante en cada rotación dio
# un IoU medio de 0.30510. Esta comprobación sigue siendo interna.
# Control por bloques visuales: ajustar con 000–065 y evaluar con 066–099
# dio 0.18748 de IoU. En la dirección inversa, el resultado fue 0.00168.
```

Configuración evaluada:

```python
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            # Configuración inicial de referencia.
            UmbralHSV(
                rangos=[[[0, 90, 100], [36, 255, 255]], [[170, 90, 100], [179, 255, 255]]],
                name="umbral_hsv",
            ),
            UmbralHSV(rangos=RANGOS_HSV_CALIBRADO, name="umbral_hsv_calibrado"),
        ],
        "metricas": metricas_por_defecto(),
    }
```

## Umbral fijo y Otsu en el canal a* de Lab

```text
Comparación de dos criterios de umbralización en el canal a* de Lab.
```

Configuración evaluada:

```python
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            # Valor inicial para calibrar en dev.
            UmbralFijo(umbral=128, invertir=False, name="umbral_fijo_lab_a"),
            Otsu(invertir=False, name="otsu_lab_a"),
        ],
        "metricas": metricas_por_defecto(),
    }
```

## K-means en Lab

```text
K-means en Lab con apoyo HSV, para K = 3, 5 y 8.

# Comparación interna en los cinco folds de configs/folds_manzanas.json.
# Imágenes originales, sin refinado. El test externo se reserva para el final.
# Se usaron los mismos rangos HSV en la referencia y en los tres K.
# Se probaron apoyos mínimos de 0.02, 0.05, 0.10, 0.20, 0.35 y 0.50.
# Cada fila de abajo conserva el mejor apoyo de su K, según el IoU medio
# por imagen dentro de cada fold y la media con el mismo peso de los cinco folds.
#
# HSV de referencia: 0.32289
# K=3, apoyo 0.02:   0.08412
# K=5, apoyo 0.05:   0.16415
# K=8, apoyo 0.10:   0.25452
#
# K=8, apoyo 0.10, IoU por fold: 0.45278, 0.36910, 0.41139, 0.03391, 0.00540.
# Los rangos HSV se fijaron antes de esta comparación de K y apoyo.
```

Configuración evaluada:

```python
    comunes = {"rangos": RANGOS_HSV_CALIBRADO, "max_muestras": 10000, "semilla": 42}
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            UmbralHSV(rangos=RANGOS_HSV_CALIBRADO, name="umbral_hsv_calibrado"),
            KMeansLab(k=3, apoyo_minimo=0.02, name="kmeans_lab_k3", **comunes),
            KMeansLab(k=5, apoyo_minimo=0.05, name="kmeans_lab_k5", **comunes),
            KMeansLab(k=8, apoyo_minimo=0.10, name="kmeans_lab_k8", **comunes),
        ],
        "metricas": metricas_por_defecto(),
    }
```

## Watershed

```text
Watershed con marcadores sobre la máscara HSV calibrada.

# Comparación interna en los cinco folds de configs/folds_manzanas.json.
# Imágenes originales. La máscara candidata es HSV calibrado.
# La fracción de distancia se aplica al máximo de cada componente candidato.
# IoU medio por imagen dentro de cada fold y media de folds con igual peso:
#   HSV: 0.32289
#   Watershed con fracción 0.4: 0.23898
#   Watershed con fracción 0.5: 0.23106
#   Watershed con fracción 0.6: 0.22112
#   Watershed con fracción 0.7: 0.20973
#   Watershed con fracción 0.8: 0.19980
# La fracción 0.4 también fue la mejor al ajustar en cuatro folds y rotarlos.
# Las referencias son binarias. Las etiquetas de Watershed sirven para la
# inspección visual de instancias. El test externo se reserva para el final.
```

Configuración evaluada:

```python
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            UmbralHSV(rangos=RANGOS_HSV_CALIBRADO, name="umbral_hsv_calibrado"),
            WatershedHSV(
                rangos=RANGOS_HSV_CALIBRADO, fraccion_distancia=0.4, name="watershed_hsv_f04"
            ),
        ],
        "metricas": metricas_por_defecto(),
    }
```

## Crecimiento de regiones

```text
Crecimiento de regiones en Lab a partir de las semillas HSV.

# Comparación interna en los cinco folds de configs/folds_manzanas.json.
# Imágenes originales, sin refinado. El test externo se reserva para el final.
# Semillas: misma máscara HSV calibrada que la referencia.
# Distancia euclídea en el Lab uint8 de OpenCV, con cuatro vecinos por píxel.
#
# Tolerancia:          0       1       2       3       4       5
# IoU medio:       0.32296 0.32321 0.32372 0.32427 0.32450 0.32338
# Tolerancia:          6       8       10      12      16
# IoU medio:       0.31753 0.27439 0.20106 0.14003 0.06832
# HSV de referencia: 0.32289. Se promedió el IoU por imagen dentro de cada
# fold y luego los cinco folds con igual peso.
# Elegir tolerancia en cuatro folds y medir en el restante dio 0.31681
# de media. Los rangos HSV se mantuvieron fijos durante esa comprobación.
```

Configuración evaluada:

```python
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            UmbralHSV(rangos=RANGOS_HSV_CALIBRADO, name="umbral_hsv_calibrado"),
            CrecimientoRegiones(
                rangos=RANGOS_HSV_CALIBRADO, tolerancia=4, name="crecimiento_lab_t4"
            ),
        ],
        "metricas": metricas_por_defecto(),
    }
```

## Mean Shift

```text
Mean Shift piramidal en Lab con apoyo HSV.

# Comparación interna en los cinco folds de configs/folds_manzanas.json.
# Imágenes originales, sin refinado. El test externo se reserva para el final.
# Mean Shift piramidal en Lab, con maxLevel=1 y hasta cinco iteraciones.
# Se probaron radios espaciales de 3 y 7 píxeles, radios de color de 10 y 20
# y apoyos HSV mínimos de 0.05, 0.10, 0.20, 0.35 y 0.50. La tolerancia de
# unión entre colores modales vecinos se mantuvo en 6.
#
# IoU medio por imagen dentro de cada fold y media de folds con igual peso:
#   HSV: 0.32289
#   Radio espacial 3, color 10, mejor apoyo 0.35: 0.33935
#   Radio espacial 3, color 20, mejor apoyo 0.35: 0.35326
#   Radio espacial 7, color 10, mejor apoyo 0.35: 0.33855
#   Radio espacial 7, color 20, mejor apoyo 0.35: 0.35739
# Elegir los parámetros en cuatro folds y medir en el restante dio 0.34396
# de media. Los rangos HSV se mantuvieron fijos durante esa comprobación.
```

Configuración evaluada:

```python
    comunes = {
        "rangos": RANGOS_HSV_CALIBRADO,
        "radio_color": 20,
        "tolerancia_union": 6,
        "apoyo_minimo": 0.35,
    }
    return {
        "preprocesadores": [Chain([], name="baseline")],
        "segmentadores": [
            UmbralHSV(rangos=RANGOS_HSV_CALIBRADO, name="umbral_hsv_calibrado"),
            MeanShiftLab(radio_espacial=3, name="mean_shift_lab_r3", **comunes),
            MeanShiftLab(radio_espacial=7, name="mean_shift_lab_r7", **comunes),
        ],
        "metricas": metricas_por_defecto(),
    }
```
