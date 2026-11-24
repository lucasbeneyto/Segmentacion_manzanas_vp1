"""Vista de alto nivel del dataset: estadísticas, filtrado y subconjuntos.

`AppleDataset` envuelve a un `ImageLoader` y añade lo que el pipeline y la
memoria del proyecto necesitan saber del conjunto de datos: número de imágenes,
resolución, porcentaje medio de píxeles de manzana, muestras con/sin fruto, etc.
También permite quedarse con un subconjunto (split o selección manual) sin
duplicar imágenes en memoria.
"""

from __future__ import annotations

from typing import Iterator, Sequence, Iterable
from collections import Counter

from apple_seg.data.loader import ImageLoader
from apple_seg.core.types import Sample

import cv2
import numpy as np

class AppleDataset:
    """Conjunto de muestras con utilidades de inspección y submuestreo."""

    def __init__(self, loader: ImageLoader, indices: Sequence[int] | None = None) -> None:
        self._loader = loader
        total = len(loader)

        if indices is None:
            self._indices: list[int] = list(range(total))
        else:
            self._indices = [int(i) for i in indices]
            fuera = [i for i in self._indices if not 0 <= i < total]
            if fuera:
                raise IndexError(f"Índices fuera del rango del loader (0..{total - 1}): {fuera[:5]}")

        # La variable descripcion guardará las métricas calculadas del dataset 
        self._descripcion: dict | None = None

    # --- Funciones de acceso ---
    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, position: int) -> Sample:
        """
        Devuelve la muestra del dataset (imagen original y su máscara de referencia) en
        la posición dada dentro de esta vista. 
        """
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(f"Posición fuera de rango: {position} (la vista tiene {len(self)} muestras)")
        
        return self._loader[self._indices[position]]
    
    def __iter__(self) -> Iterator[Sample]:
        for position in range(len(self)):
            yield self[position]

    def sample_ids(self) -> list[str]:
        """
        Identificadores de las muestras de esta vista
        """
        ids = self._loader.sample_ids()
        return [ids[i] for i in self._indices]

    def get_by_id(self, sample_id: str) -> Sample:
        """
        Devuelve la muestra correspondiente al identificador dado, siempre y cuando se encuentre
        entre las muestras de esta vista.
        """
        indice = self._loader.index_of(sample_id)
        if indice not in set(self._indices):
            raise KeyError(f"La muestra '{sample_id}' no pertenece a esta vista")
        return self._loader[indice]

    # --- Funciones de subconjuntos ---
    def subset(self, positions: Sequence[int]) -> "AppleDataset":
        """Nueva vista del dataset limitada a las posiciones/índices dadas."""
        indices = [self._indices[p if p >= 0 else p + len(self)] for p in positions]
        return AppleDataset(self._loader, indices)

    def subset_by_ids(self, sample_ids: Iterable[str]) -> "AppleDataset":
        """
        Nueva vista del dataset con las muestras indicadas y en el orden que se dan.
        
        Por este método entran los splits: se guardan por identificador,
        no por índice, y el orden recibido se respeta para que dos ejecuciones
        con el mismo split recorran las imágenes en el mismo orden.
        """
        indices_permitidos = set(self._indices)
        indices: list[int] = []
        ausentes: list[str] = []
        for sid in sample_ids:
            try:
                indice = self._loader.index_of(sid)
            except KeyError:
                ausentes.append(sid)
                continue
            if indice not in indices_permitidos:
                ausentes.append(sid)
                continue
            indices.append(indice)

        if ausentes:
            raise KeyError(
                f"{len(ausentes)} muestras del split no están en esta vista "
                f"(p. ej.: {', '.join(ausentes[:5])}). ¿Se ha regenerado el dataset "
                f"sin regenerar configs/split.json?"
            )

        return AppleDataset(self._loader, indices)

    def apply_split(self, split: dict[str, list[str]]) -> dict[str, "AppleDataset"]:
        """
        Convierte un split {'dev': [ids], 'test': [ids]} en vistas del dataset.

        Lo consume el runner: `vistas = dataset.apply_split(load_split(ruta))`
        y después `vistas["dev"]` para ajustar y `vistas["test"]` para evaluar.
        """
        return {nombre: self.subset_by_ids(ids) for nombre, ids in split.items()}

    def with_fruit(self) -> "AppleDataset":
        """
        Vista del dataset con solo las muestras cuyo ground truth tiene algún píxel de manzana.
        
        Útil para informar métricas sin el sesgo de las imágenes vacías, que
        dan valores degenerados. Lee todo el dataset: no llamarla en bucles.
        """
        posiciones = [
            p for p, s in enumerate(self) if s.gt_mask is not None and bool(s.gt_mask.any())
        ]
        return self.subset(posiciones)

    # --- Funciones de estadísticas sobre el dataset ---
    def describe(self, min_area: int = 0, force: bool = False) -> dict:
        """
        Estadísticas descriptivas del conjunto.
        
        Recorre TODO el dataset leyendo de disco, así que tarda; el resultado
        queda memorizado y las llamadas siguientes son inmediatas.

        El diccionario devuelto es serializable a JSON (solo tipos nativos),
        para poder volcarlo junto a los resultados de un run.

        Args:
            min_area: Área mínima en píxeles para contar una componente conexa
                como manzana. 0 = contar todas, incluidas motas de ruido.
            force: Recalcular ignorando el valor memorizado.
        """
        if self._descripcion is not None and not force:
            return self._descripcion

        resoluciones: Counter = Counter()
        ratios: list[float] = []
        recuentos: list[int] = []
        sin_fruto: list[str] = []
        sin_gt: list[str] = []

        for sample in self:
            alto, ancho = sample.shape
            # La resolucion que se expone es tras el resize del dataloader
            # Lo que guarda el la resolucion con la que se trabaja, NO la original de las imágenes
            resoluciones[f"{ancho}x{alto}"] += 1

            if sample.gt_mask is None:
                sin_gt.append(sample.sample_id)
                continue

            ratios.append(float(sample.gt_mask.mean()))
            n_manzanas = self._contar_manzanas(sample, min_area)
            recuentos.append(n_manzanas)
            if n_manzanas == 0:
                sin_fruto.append(sample.sample_id)

        self._descripcion = {
            "n_muestras": len(self),
            "resoluciones": dict(resoluciones),
            "sin_ground_truth": sin_gt,
            "pixeles_manzana": self._resumen(ratios),
            "manzanas_por_imagen": self._resumen([float(n) for n in recuentos]),
            "total_manzanas": int(sum(recuentos)),
            "imagenes_sin_fruto": sin_fruto,
            "min_area_usada": min_area,
        }
        return self._descripcion

    @staticmethod  
    def _contar_manzanas(sample: Sample, min_area: int = 0) -> int:
        """
        Número de manzanas en el ground truth de una muestra.

        Si el loader conservó el mapa de etiquetas (`keep_instances=True`), el
        recuento es exacto. Si no, se cuentan componentes conexas de la máscara
        booleana, y entonces DOS MANZANAS EN CONTACTO CUENTAN COMO UNA: el
        número es un límite inferior, no la verdad.
        """
        if sample.gt_mask is None:
            return 0

        # El loader no mete instances al crear los samples
        # se tiene en cuenta para futuras mejoras
        etiquetas = sample.meta.get("instances")
        if etiquetas is not None:
            valores = np.unique(etiquetas)
            return int(np.count_nonzero(valores != 0))

        # Esta función de cv2 analiza regiones conectadas en una imagen binaria
        n_componentes, _, stats, _ = cv2.connectedComponentsWithStats(
            sample.gt_mask.astype(np.uint8), connectivity=8 # Incluir diagonales
        )
        if n_componentes <= 1: # solo fondo
            return 0
        areas = stats[1:, cv2.CC_STAT_AREA] # la fila 0 es el fondo
        if min_area > 0:
            return int(np.count_nonzero(areas >= min_area))
        return int(len(areas))

    @staticmethod
    def _resumen(valores: Sequence[float]) -> dict:
        """
        Media, desviación típica, mínimo y máximo, o None si no hay datos.
        """
        if not len(valores):
            return {"media": None, "std": None, "min": None, "max": None}

        array = np.asarray(valores, dtype=float)
        return {
            "media": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
        }

    def __repr__(self) -> str:
        total = len(self._loader)
        sufijo = "" if len(self) == total else f" (vista de {total})"
        return f"<AppleDataset {len(self)} muestras{sufijo}>"

