"""
Particionado del dataset en subconjuntos de ajuste y de test.

Aunque el proyecto usa técnicas clásicas (sin entrenamiento), varios métodos
tienen umbrales y parámetros que se eligen mirando imágenes. Para que la
evaluación sea honesta, esos parámetros se ajustan sobre el split de
desarrollo (`dev`) y las métricas que se reportan se calculan sobre `test`.

Los splits son deterministas (semilla fija) y se guardan en disco para que todo
el equipo trabaje exactamente con la misma partición.

IMPORTANTE -- el reparto es POR BLOQUES CONTIGUOS, no por fotograma suelto.
Las imágenes de este dataset son fotogramas de un mismo recorrido en vídeo, así
que dos índices consecutivos enseñan las mismas manzanas desde ángulos algo
distintos. Repartirlos al azar uno a uno metería la misma fruta en `dev` y en
`test` y las métricas saldrían infladas sin significar nada. 
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

# Claves de la partición. El fichero JSON es plano: {"dev": [...], "test": [...]}
# y nada más, porque es justo lo que consume AppleDataset.apply_split.
CLAVE_DEV = "dev"
CLAVE_TEST = "test"

def random_split(
        sample_ids: Sequence[str], dev_ratio: float = 0.8, seed: int = 42, block_size: int = 5,
) -> dict[str, list[str]]:
    """
    Reparto reproducible por bloques en {'dev': [...], 'test': [...]}.

    La secuencia ordenada de identificadores se corta en bloques contiguos de
    `block_size` muestras; los bloques se barajan con la semilla y se asignan
    enteros a `dev` hasta cubrir la proporción pedida.

    Args:
        sample_ids: Identificadores de las muestras (normalmente `loader.sample_ids()`).
        dev_ratio: Fracción aproximada de muestras que van a `dev`. Con bloques
            el reparto es aproximado: se asignan bloques completos, así que el
            tamaño real de `dev` es el múltiplo de `block_size` más cercano por
            debajo o justo por encima del objetivo.
        seed: Semilla del barajado. Fijarla es lo que hace la partición
            reproducible entre máquinas.
        block_size: Fotogramas por bloque. `1` degenera en un reparto aleatorio
            por fotograma, que para este dataset es INCORRECTO (fuga de datos);
            está permitido solo para datasets de imágenes independientes.

    Returns:
        Diccionario con las claves 'dev' y 'test', cada una con sus
        identificadores ordenados.
    """
    # Ordenar es obligatorio, no cosmético: el orden de entrada puede depender
    # del sistema de ficheros, y entonces la semilla no garantiza nada.
    ids = sorted(str(s) for s in sample_ids)

    if not ids:
        raise ValueError("No hay muestras que repartir: 'sample_ids' está vacio.")

    repetidos = len(ids) - len(set(ids))
    if repetidos:
        raise ValueError(f"Hay {repetidos} identificadores repetidos en 'sample_ids'.")

    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"'dev_ratio' debe estar en (0, 1), no {dev_ratio}")

    if block_size < 1:
        raise ValueError(f"`block_size` debe ser >= 1, no {block_size}.")

    total = len(ids)
    bloques = [ids[i: i + block_size] for i in range(0, total, block_size)]

    if len(bloques) < 2:
        raise ValueError(
            f"Con block_size={block_size} y {total} muestras sale un único bloque, "
            f"así que uno de los dos subconjuntos quedaría vacío. Reduce `block_size`."
        )

    # Generador local: random.seed() toca el estado global del proceso y
    # cualquier otro módulo que use `random` cambiaría la partición.
    rng = random.Random(seed)
    orden = list(range(len(bloques)))
    rng.shuffle(orden)

    objetivo = round(total * dev_ratio)
    objetivo = max(1, min(objetivo, total-1)) # ni dev ni test pueden quedar vacíos

    indices_dev: set[int] = set()
    n_dev = 0
    for indice in orden:
        if n_dev >= objetivo:
            break
        indices_dev.add(indice)
        n_dev += len(bloques[indice])

    dev: list[str] = []
    test: list[str] = []
    for indice, bloque in enumerate(bloques):
        (dev if indice in indices_dev else test).extend(bloque)

    if not dev or not test:
        raise ValueError(
            f"El reparto dejó un subconjunto vacío (dev={len(dev)}, test={len(test)}) "
            f"con total={total}, dev_ratio={dev_ratio}, block_size={block_size}."
        )

    # Ordenados dentro de cada split: el orden no afecta a las métricas 
    # pero hace el JSON más legible.
    return {CLAVE_DEV: sorted(dev), CLAVE_TEST: sorted(test)}
    
    
def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    """
    Guarda la partición en JSON para compartirla en el repositorio.

    El fichero es plano, `{"dev": [...], "test": [...]}`, sin metadatos: es
    exactamente lo que `AppleDataset.apply_split` espera recibir. La semilla y
    el ratio con que se generó son los valores por defecto de `scripts/make_split.py`.
    """
    _validar_particion(split, origen=("la partición a guardar"))

    destino = Path(path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as fichero:
        json.dump(split, fichero, indent=2, ensure_ascii=False)
        fichero.write("\n")  # ficheros de texto acabados en salto de línea


def load_split(path: str | Path) -> dict[str, list[str]]:
    """
    Carga una partición previamente guardada.
    
    Valida la estructura, pero NO comprueba que los identificadores existan en
    el dataset: de eso se encarga `AppleDataset.subset_by_ids`, que sabe qué
    muestras tiene delante y da mejor mensaje de error.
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
    """
    Comprueba que la partición es utilizable. Lanza ValueError si no.

    La comprobación que de verdad importa es la de solapamiento: una muestra
    que esté en `dev` y en `test` a la vez significa ajustar y evaluar sobre la
    misma imagen, y entonces los resultados no valen.
    """
    faltan = {CLAVE_DEV, CLAVE_TEST} - set(split) # Comprueba existencia unica de las dos claves dev y test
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

    
    solapan = sorted(set(split[CLAVE_DEV]).intersection(set(split[CLAVE_TEST])))
    if solapan:
        raise ValueError(
            f"{len(solapan)} muestras de {origen} están en 'dev' y en 'test' a la vez "
            f"(p. ej.: {', '.join(solapan[:5])}). Ajustar y evaluar sobre las mismas "
            f"imágenes invalida los resultados."
        )



# Validación cruzada por bloques, DENTRO del split `dev`.
# El proyecto tiene dos niveles de partición:
#   1. random_split -> dev (ajuste) | test (reservado, se mira UNA vez)
#   2. block_kfold  -> k folds dentro de dev, cada uno {train, val}

# Los hiperparámetros se eligen por la media +- desviación entre folds medida
# sobre `val`; la configuración ganadora se mide una única vez sobre `test`.
CLAVE_TRAIN = "train"
CLAVE_VAL = "val"


def block_kfold(sample_ids: Sequence[str], k: int = 4, block_size: int = 5, seed: int = 42) -> list[dict[str, list[str]]]:
    """
    Divide `sample_ids` en k folds de validación cruzada por bloques.

    Recibe los identificadores del split `dev`, no el dataset entero: `test`
    no participa en la validación cruzada.

    Args:
        sample_ids: Identificadores a repartir (normalmente los de `dev`).
        k: Número de folds.
        block_size: Fotogramas contiguos por bloque.
        seed: Semilla del barajado de bloques.

    Returns:
        Lista de k diccionarios `{'train': [...], 'val': [...]}`. La posición
        en la lista es el número de fold, y aparece como columna `fold` en la
        tabla larga de resultados.

    Información de implementación:
        - Los k conjuntos `val` son disjuntos entre sí y su unión es
          exactamente `sample_ids`: cada muestra se valida una y solo una vez.
        - En cada fold, `train` y `val` son disjuntos y su unión es
          `sample_ids`.
        - Ningún bloque se parte entre `train` y `val`.
        - Mismos ids, mismo `k` y mismo `seed` -> mismos folds.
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

    # Reparto en rueda: los bloques ya barajados se van repartiendo uno a cada
    # fold por turnos. Así los folds quedan equilibrados (difieren como mucho en
    # un bloque) sin necesidad de que k divida al número de bloques.
    val_por_fold: list[list[str]] = [[] for _ in range(k)] 
    for posicion, indice in enumerate(orden):
        val_por_fold[posicion%k].extend(bloques[indice])

    folds: list[dict[str, list[str]]] = []
    for indice_fold, val in enumerate(val_por_fold):
        en_val = set(val)
        train = [i for i in ids if i not in en_val]
        if not train or not val:
            raise ValueError(f"El fold {indice_fold} quedaría con train={len(train)} y val={len(val)}.")

        folds.append({CLAVE_TRAIN: sorted(train), CLAVE_VAL: sorted(val)})

    
    _validar_folds(folds, origen="block_kfold") # Comprobacion de que cumpla con los requisitos 
    return folds


def save_folds(folds: list[dict[str, list[str]]], path: str | Path) -> None:
    """
    Guarda los folds en JSON como lista de objetos {'train': [...], 'val': [...]}.

    A diferencia de `split.json`, que es plano por decisión explícita, este
    fichero es una LISTA, porque el índice es el número de fold.
    """
    _validar_folds(folds, origen="los folds a guardar")

    destino = Path(path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as fichero:
        json.dump(folds, fichero, indent=2, ensure_ascii=False)
        fichero.write("\n")


def load_folds(path: str | Path) -> list[dict[str, list[str]]]:
    """
    Carga los folds guardados por `save_folds`.

    Como `load_split`, valida la estructura pero no que los identificadores
    existan en el dataset: de eso se encarga `AppleDataset.subset_by_ids`.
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
    """
    Comprueba que los folds son utilizables. Lanza ValueError si no.

    La comprobación crítica es la de `_validar_particion` aplicada a cada
    fold: un identificador en `train` y en `val` a la vez significa ajustar y
    validar sobre la misma imagen.
    """
    if not isinstance(folds, list) or not folds:
        raise ValueError(f"{origen} no es una lista de folds no vacía.")

    conjunto_global: set[str] = set()
    primero = True
    fold_de_validacion: dict[str, int] = {}

    for indice, fold in enumerate(folds):
        etiqueta = f"el fold {indice} de {origen}"

        # Comprobación de los dos subconjuntos
        faltan = {CLAVE_TRAIN, CLAVE_VAL} - set(fold)
        if faltan:
            raise ValueError(f"A {etiqueta} le faltan las claves {sorted(faltan)}; tiene {sorted(fold)}."
            )

        # Cada lista de índices: str, no vacía, sin repetidos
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
