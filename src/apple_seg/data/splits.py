"""Particiones del dataset para ajustar, validar y probar los métodos.

Los fotogramas seguidos pueden mostrar las mismas manzanas desde ángulos
distintos. Se reparten por bloques para no separar fotogramas del mismo bloque
entre ajuste y evaluación. La semilla y los JSON permiten repetir el reparto.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

# Claves del JSON de particion
CLAVE_DEV = "dev"
CLAVE_TEST = "test"

def random_split(
        sample_ids: Sequence[str], dev_ratio: float = 0.8, seed: int = 42, block_size: int = 5,
) -> dict[str, list[str]]:
    """Reparte bloques de imágenes entre `dev` y `test`.

    Args:
        sample_ids: Ids de las imágenes, normalmente de `loader.sample_ids()`.
        dev_ratio: Fracción aproximada para `dev`. Se añaden bloques enteros
            hasta alcanzar el objetivo, así que puede quedar por encima.
        seed: Semilla para barajar los bloques.
        block_size: Fotogramas por bloque. Usar `1` solo con imágenes independientes.

    Returns:
        Diccionario con los ids ordenados de `dev` y `test`.

    Raises:
        ValueError: Ids vacíos o repetidos, parámetros fuera de rango o reparto
            que deja un subconjunto vacío.
    """
    # Ordenamos los ids para que la particion sea reproducible
    # El orden de entrada puede variar según el sistema de ficheros
    ids = sorted(str(s) for s in sample_ids)

    # Comprobacion de los identificadores y los parametros del reparto
    if not ids:
        raise ValueError("No hay muestras que repartir: 'sample_ids' está vacio.")

    repetidos = len(ids) - len(set(ids))
    if repetidos:
        raise ValueError(f"Hay {repetidos} identificadores repetidos en 'sample_ids'.")

    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"'dev_ratio' debe estar en (0, 1), no {dev_ratio}")

    if block_size < 1:
        raise ValueError(f"`block_size` debe ser >= 1, no {block_size}.")

    # Bloques de fotogramas contiguos, con un último bloque más corto si sobran imágenes
    total = len(ids)
    bloques = [ids[i: i + block_size] for i in range(0, total, block_size)]

    if len(bloques) < 2:
        raise ValueError(
            f"Con block_size={block_size} y {total} muestras sale un único bloque, "
            f"así que uno de los dos subconjuntos quedaría vacío. Reduce `block_size`."
        )

    # Generador local para que el barajado no dependa del estado global de random
    rng = random.Random(seed)
    orden = list(range(len(bloques)))
    rng.shuffle(orden)

    # Objetivo de imágenes para dev, dejando al menos una para test
    objetivo = round(total * dev_ratio)
    objetivo = max(1, min(objetivo, total-1))

    # Se añaden bloques enteros hasta alcanzar o superar el objetivo de dev
    indices_dev: set[int] = set()
    n_dev = 0
    for indice in orden:
        if n_dev >= objetivo:
            break
        indices_dev.add(indice)
        n_dev += len(bloques[indice])

    # Los bloques que no se eligieron para dev van a test
    dev: list[str] = []
    test: list[str] = []
    for indice, bloque in enumerate(bloques):
        (dev if indice in indices_dev else test).extend(bloque)

    if not dev or not test:
        raise ValueError(
            f"El reparto dejó un subconjunto vacío (dev={len(dev)}, test={len(test)}) "
            f"con total={total}, dev_ratio={dev_ratio}, block_size={block_size}."
        )

    # Identificadores ordenados para que el JSON se lea más facilmente
    return {CLAVE_DEV: sorted(dev), CLAVE_TEST: sorted(test)}
    
    
def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    """Comprueba la partición y la guarda en `path` como JSON.

    El formato es `{"dev": [...], "test": [...]}`, sin metadatos, tal como lo
    recibe `AppleDataset.apply_split`. Lanza `ValueError` si la partición no es válida.
    """
    _validar_particion(split, origen=("la partición a guardar"))

    destino = Path(path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as fichero:
        json.dump(split, fichero, indent=2, ensure_ascii=False)
        fichero.write("\n")  # ficheros de texto acabados en salto de línea


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Lee y comprueba la partición guardada en `path`.

    Lanza `FileNotFoundError` si falta el fichero y `ValueError` si el JSON
    no contiene una partición válida. La existencia de los ids en el dataset
    se comprueba después en `AppleDataset.subset_by_ids`.
    """
    origen = Path(path)
    if not origen.is_file():
        raise FileNotFoundError(
            f"No existe la partición {origen}. Genérala una sola vez con:\n"
            f"    python scripts/make_split.py --dev-ratio 0.2 --seed 42"
        )

    with origen.open("r", encoding="utf-8") as fichero:
        datos = json.load(fichero)

    if not isinstance(datos, dict):
        raise ValueError(f"{origen} no contiene un objeto JSON, sino {type(datos).__name__}.")

    split = {str(nombre): list(ids) for nombre, ids in datos.items()}
    _validar_particion(split, origen=str(origen))
    return split
    

def _validar_particion(split: dict[str, list[str]], origen: str) -> None:
    """Comprueba las listas de ids y que no se solapen `dev` y `test`.

    Si falla una comprobación, lanza `ValueError` e indica el `origen`.
    """
    # Claves obligatorias y listas de identificadores sin repetidos
    faltan = {CLAVE_DEV, CLAVE_TEST} - set(split)
    if faltan:
        raise ValueError(f"A {origen} le faltan las claves {sorted(faltan)}; tiene {sorted(split)}.")

    for nombre, ids in split.items():
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError(f"El split '{nombre}' de {origen} no es una lista de cadenas.")
        if not ids:
            raise ValueError(f"El split '{nombre}' de {origen} está vacío.")
        if len(ids) != len(set(ids)):
            repetidos = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"El split '{nombre}' de {origen} repite muestras: {repetidos[:5]}")

    
    # Sin imágenes compartidas entre ajuste y test
    solapan = sorted(set(split[CLAVE_DEV]).intersection(set(split[CLAVE_TEST])))
    if solapan:
        raise ValueError(
            f"{len(solapan)} muestras de {origen} están en 'dev' y en 'test' a la vez "
            f"(p. ej.: {', '.join(solapan[:5])}). Ajustar y evaluar sobre las mismas "
            f"imágenes invalida los resultados."
        )



# Separamos las imágenes en dev y test
# Dentro de dev hacemos k folds con sus imágenes de ajuste y validacion

# Los hiperparametros se eligen con los resultados de validacion
# La desviacion entre folds nos sirve para ver la estabilidad
# El test lo reservamos para evaluar la configuracion ganadora
CLAVE_TRAIN = "train"
CLAVE_VAL = "val"


def block_kfold(sample_ids: Sequence[str], k: int = 4, block_size: int = 5, seed: int = 42) -> list[dict[str, list[str]]]:
    """Reparte los ids de `dev` en `k` folds sin dividir los bloques.

    Cada imagen se valida en un solo fold. En ese fold no aparece en `train`.
    Con los mismos ids, tamaño de bloque y semilla se repite el reparto.

    Args:
        sample_ids: Ids de `dev`, sin las imágenes de `test`.
        k: Número de folds.
        block_size: Fotogramas contiguos por bloque.
        seed: Semilla del barajado de bloques.

    Returns:
        Lista de diccionarios con los ids ordenados de `train` y `val`. La
        posición en la lista es el número de fold que se guarda en los resultados.

    Raises:
        ValueError: Ids vacíos o repetidos, parámetros fuera de rango o menos
            bloques que folds.
    """
    ids = sorted(str(s) for s in sample_ids)

    if not ids:
        raise ValueError("No hay muestras que repartir: `sample_ids` está vacío.")

    repetidos = len(ids) - len(set(ids))
    if repetidos:
        raise ValueError(f"Hay {repetidos} identificadores repetidos en `sample_ids`.")

    if k < 2:
        raise ValueError(f"`k` debe ser >= 2, no {k}. Con k=1 no hay validación cruzada.")

    if block_size < 1:
        raise ValueError(f"`block_size` debe ser >= 1, no {block_size}.")

    total = len(ids)
    bloques = [ids[i : i + block_size] for i in range(0, total, block_size)]
    if len(bloques) < k:
        raise ValueError(
            f"Con block_size={block_size} y {total} muestras salen {len(bloques)} bloques, "
            f"menos que los k={k} folds pedidos. Reduce `block_size` o `k`."
        )

    rng = random.Random(seed)
    orden = list(range(len(bloques)))
    rng.shuffle(orden)

    # Damos un bloque a cada fold por turno
    # Así los folds difieren como mucho en un bloque
    val_por_fold: list[list[str]] = [[] for _ in range(k)] 
    for posicion, indice in enumerate(orden):
        val_por_fold[posicion%k].extend(bloques[indice])

    # El ajuste de cada fold usa todos los bloques que no están en su validacion
    folds: list[dict[str, list[str]]] = []
    for indice_fold, val in enumerate(val_por_fold):
        en_val = set(val)
        train = [i for i in ids if i not in en_val]
        if not train or not val:
            raise ValueError(f"El fold {indice_fold} quedaría con train={len(train)} y val={len(val)}.")

        folds.append({CLAVE_TRAIN: sorted(train), CLAVE_VAL: sorted(val)})

    
    # Comprobacion del reparto antes de devolver los folds
    _validar_folds(folds, origen="block_kfold")
    return folds


def save_folds(folds: list[dict[str, list[str]]], path: str | Path) -> None:
    """Comprueba los folds y los guarda en `path` como lista JSON.

    La posición de cada elemento es el número de fold. Lanza `ValueError`
    si el reparto no es válido.
    """
    _validar_folds(folds, origen="los folds a guardar")

    destino = Path(path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as fichero:
        json.dump(folds, fichero, indent=2, ensure_ascii=False)
        fichero.write("\n")


def load_folds(path: str | Path) -> list[dict[str, list[str]]]:
    """Lee y comprueba la lista de folds guardada en `path`.

    Lanza `FileNotFoundError` si falta el fichero y `ValueError` si el JSON
    no contiene folds válidos. Los ids se comprueban contra el dataset después.
    """
    origen = Path(path)
    if not origen.is_file():
        raise FileNotFoundError(
            f"No existen los folds {origen}. Genéralos una sola vez con:\n"
            f"    python scripts/make_split.py --dev-ratio 0.8 --block-size 5 "
            f"--k-folds 4 --seed 42"
        )
    
    with origen.open("r", encoding="utf-8") as fichero:
        datos = json.load(fichero)

    if not isinstance(datos, list):
        raise ValueError(
            f"{origen} debería contener una LISTA de folds, no {type(datos).__name__}. "
            f"A diferencia de split.json, aquí el índice de la lista es el nº de fold."
        )

    folds: list[dict[str, list[str]]] = []
    for posicion, fold in enumerate(datos):
        if not isinstance(fold, dict):
            raise ValueError(
                f"El fold {posicion} de {origen} no es un objeto JSON, "
                f"sino {type(fold).__name__}."
            )
        folds.append({str(nombre): list(ids) for nombre, ids in fold.items()})

    _validar_folds(folds, origen=str(origen))
    return folds


def _validar_folds(folds: list[dict[str, list[str]]], origen: str) -> None:
    """Comprueba que todos los folds reparten las mismas imágenes.

    Dentro de cada fold, `train` y `val` no pueden compartir imágenes.
    Entre todos los folds, cada imagen debe aparecer una vez en `val`.
    Si falla una comprobación, lanza `ValueError` e indica el `origen`.
    """
    if not isinstance(folds, list) or not folds:
        raise ValueError(f"{origen} no es una lista de folds no vacía.")

    conjunto_global: set[str] = set()
    primero = True
    fold_de_validacion: dict[str, int] = {}

    for indice, fold in enumerate(folds):
        etiqueta = f"el fold {indice} de {origen}"

        # Comprobacion de los dos subconjuntos
        faltan = {CLAVE_TRAIN, CLAVE_VAL} - set(fold)
        if faltan:
            raise ValueError(f"A {etiqueta} le faltan las claves {sorted(faltan)}; tiene {sorted(fold)}."
            )

        # Listas de identificadores: cadenas, sin repetidos y con al menos una muestra
        for nombre in (CLAVE_TRAIN, CLAVE_VAL):
            ids = fold[nombre]
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError(f"'{nombre}' en {etiqueta} no es una lista de cadenas.")
            if not ids:
                raise ValueError(f"'{nombre}' en {etiqueta} está vacío.")
            if len(ids) != len(set(ids)):
                repetidos = sorted({i for i in ids if ids.count(i) > 1})
                raise ValueError(f"'{nombre}' en {etiqueta} repite muestras: {repetidos[:5]}")

        # No hay solapamiento de train y val
        train = set(fold[CLAVE_TRAIN])
        val = set(fold[CLAVE_VAL])

        solapan = sorted(train.intersection(val))
        if solapan:
            raise ValueError(
                f"{len(solapan)} muestras de {etiqueta} están en 'train' y en 'val' a la "
                f"vez (p. ej.: {', '.join(solapan[:5])}). Ajustar y validar sobre las "
                f"mismas imágenes invalida la comparación entre configuraciones."
            )

        # Entre folds: todos reparten el mismo conjunto de imágenes global
        actual = train.union(val)
        if primero:
            conjunto_global, primero = actual, False
        elif actual != conjunto_global:
             raise ValueError(
                f"{etiqueta} reparte un conjunto distinto al del fold 0 "
                f"(sobran: {sorted(actual - conjunto_global)[:5]}; "
                f"faltan: {sorted(conjunto_global - actual)[:5]}). Los k folds deben repartir "
                f"las mismas muestras, las del split 'dev'."
            )

        # Entre folds, no se validan muestras dos veces
        for sample_id in val:
            if sample_id in fold_de_validacion:
                raise ValueError(
                    f"La muestra '{sample_id}' se valida en el fold "
                    f"{fold_de_validacion[sample_id]} y también en el {indice}. En "
                    f"validación cruzada cada muestra se valida una sola vez."
                )
            fold_de_validacion[sample_id] = indice

    # Al final, toda muestra se valida en algún fold
    sin_validar = sorted(conjunto_global - set(fold_de_validacion))
    if sin_validar:
        raise ValueError(
            f"{len(sin_validar)} muestras de {origen} no se validan en ningún fold "
            f"(p. ej.: {', '.join(sin_validar[:5])}). La unión de los 'val' debe cubrir "
            f"todo el split 'dev'."
        )
