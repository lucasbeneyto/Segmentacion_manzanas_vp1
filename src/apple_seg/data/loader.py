"""Cargador de imágenes: contrato `ImageLoader` + implementación sobre disco.

Responsabilidades del bloque:
    - localizar los pares (imagen, máscara de referencia),
    - leerlos con OpenCV,
    - normalizarlos a las convenciones de `core.types` (BGR uint8 / bool),
    - entregar objetos `Sample`.

Ningún otro módulo debe leer ficheros del dataset directamente.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from apple_seg.core.types import Mask, Sample, as_mask

def _imread(path: Path, flags: int) -> np.ndarray:
    """
    Lee una imagen con OpenCV y falla de forma explícita si no puede.

    `cv2.imread` devuelve None en silencio ante un fichero corrupto, un formato
    no soportado o una ruta con caracteres no ASCII. Si esto pasa, se reintenta 
    decodificando los bytes a mano.
    """

    image = cv2.imread(str(path), flags) 
    # Intentar decodificar bytes a mano si falla la lectura
    if image is None:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size:
            image = cv2.imdecode(data, flags)
    if image is None:
        raise OSError(f"No se pudo leer la imagen: {path}")
    return image

class ImageLoader(ABC):
    """CLASE PADRE del bloque de datos.

    Un loader es iterable y direccionable por índice; expone además los
    identificadores de las muestras para poder hacer splits reproducibles.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Número de muestras disponibles."""

    @abstractmethod
    def __getitem__(self, index: int) -> Sample:
        """Devuelve la muestra i-ésima ya normalizada."""

    @abstractmethod
    def sample_ids(self) -> list[str]:
        """Lista de identificadores, en el mismo orden que la indexación."""

    def __iter__(self) -> Iterator[Sample]:
        for i in range(len(self)):
            yield self[i]

    def index_of(self, sample_id: str) -> int:
        """Posición de una muestra a partir de su identificador.

        Los splits se guardan por identificador, no por índice; este método es
        el puente para que el runner recupere las muestras de un split. El mapa
        se construye en la primera llamada y se reutiliza: los loaders no
        cambian de contenido después de construirse.
        """
        mapa = getattr(self, "_id_index", None)
        if mapa is None:
            mapa = {sid: i for i, sid in enumerate(self.sample_ids())}
            self._id_index = mapa
        if sample_id not in mapa:
            raise KeyError(f"La muestra '{sample_id}' no está en este loader")
        return mapa[sample_id]

    def get_by_id(self, sample_id: str) -> Sample:
        """Devuelve una muestra por su identificador."""
        return self[self.index_of(sample_id)]

class DiskImageLoader(ImageLoader):
    """
    Loader para un dataset en disco con carpetas paralelas de imágenes y máscaras.

    Empareja cada imagen con su máscara aplicando `mask_template` sobre el nombre
    base del fichero (p. ej. "{stem}.png" o "{stem}_mask.png"), de forma que
    soporta las convenciones de nombrado habituales sin cambiar código.

    La lectura es perezosa: `__init__` solo construye el índice de rutas y
    `__getitem__` lee de disco cuando se le pide. El runner debe recorrer las
    combinaciones DENTRO del bucle de imágenes para leer cada fichero una sola
    vez; si no, una misma imagen se decodifica M x N veces.

    Args:
        images_dir: Carpeta de imágenes originales.
        masks_dir: Carpeta de máscaras de referencia (None = inferencia sin GT).
        image_glob: Patrón de búsqueda de imágenes.
        mask_template: Plantilla del nombre de la máscara a partir del stem.
        resize: (ancho, alto) opcional; si se usa, la máscara se reescala con
            interpolación NEAREST para no inventar píxeles.
        limit: Carga solo las N primeras muestras (útil para pruebas rápidas).
        keep_instances: Si True, guarda en `meta["instances"]` el mapa de
            etiquetas original de la máscara. Necesario solo si el ground truth
            codifica cada manzana con un valor distinto y se quieren métricas
            a nivel de objeto; cuesta memoria, así que está desactivado.
    """

    def __init__(self, 
        images_dir: str | Path, 
        masks_dir: str | Path | None = None, 
        image_glob: str = "*",
        mask_template: str = "{stem}.png",
        resize: tuple[int, int] | None = None,
        limit: int | None = None,
        keep_instances: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir) if masks_dir is not None else None
        self.image_glob = image_glob
        self.mask_template = mask_template
        self.resize = tuple(resize) if resize is not None else None
        self.keep_instances = keep_instances

        if not self.images_dir.is_dir():
            raise NotADirectoryError(f"No existe la carpeta de imágenes: {self.images_dir}")
        if self.masks_dir is not None and not self.masks_dir.is_dir():
            raise NotADirectoryError(f"No existe la carpeta de máscaras: {self.masks_dir}")

        rutas_imagen = sorted(p for p in self.images_dir.glob(image_glob) if p.is_file())
        if not rutas_imagen:
            raise FileNotFoundError(f"Ninguna imagen coincide con '{image_glob}' en {self.images_dir}")

        # Emparejado imagen - máscara, fallando pronto y con un mensaje útil:
        # una plantilla mal puesta es un error de configuración y debe saltar aquí.
        self._pares: list[tuple[Path, Path | None]] = []
        sin_mascara: list[str] = []
        for ruta_imagen in rutas_imagen:
            if self.masks_dir is None:
                self._pares.append((ruta_imagen, None))
                continue
            ruta_mascara = self.masks_dir / mask_template.format(stem=ruta_imagen.stem)
            if ruta_mascara.is_file():
                self._pares.append((ruta_imagen, ruta_mascara))
            else:
                sin_mascara.append(ruta_mascara.name)

        if sin_mascara:
            muestra = ", ".join(sin_mascara[:5])
            raise FileNotFoundError(
                f"Faltan {len(sin_mascara)} máscaras en {self.masks_dir} "
                f"(p. ej.: {muestra}). Revisa `mask_template` en la configuración: "
                f"ahora vale '{mask_template}'."
            )

        if limit is not None:
            self._pares = self._pares[:limit]

        self._ids = [ruta_imagen.stem for ruta_imagen, _ in self._pares]
        
    def __len__(self) -> int:
        return len(self._pares)

    def __getitem__(self, index: int) -> Sample:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Índice fuera de rango: {index} (hay {len(self)} muestras)")

        ruta_imagen, ruta_mascara = self._pares[index]
        imagen = _imread(ruta_imagen, cv2.IMREAD_COLOR)  # BGR uint8, 3 canales
        alto_original, ancho_original = imagen.shape[:2]

        etiquetas: np.ndarray | None = None
        mascara: Mask | None = None
        if ruta_mascara is not None:
            etiquetas = self._read_mask_labels(ruta_mascara)
            if etiquetas.shape[:2] != (alto_original, ancho_original):
                raise ValueError(
                    f"La máscara {ruta_mascara.name} mide {etiquetas.shape[:2]} y su imagen "
                    f"{(alto_original, ancho_original)}. El emparejamiento es incorrecto."
                )
            mascara = as_mask(etiquetas)

        if self.resize is not None:
            ancho, alto = self.resize
            imagen = cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA)
            if mascara is not None:
                # NEAREST obligatorio: cualquier otra interpolación inventa
                # valores intermedios y una máscara booleana no los admite.
                mascara = as_mask(
                    cv2.resize(mascara.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST)
                )
                if etiquetas is not None:
                    etiquetas = cv2.resize(etiquetas, (ancho, alto), interpolation=cv2.INTER_NEAREST)

        meta: dict = {
            "image_path": str(ruta_imagen),
            "mask_path": str(ruta_mascara) if ruta_mascara is not None else None,
            # El runner lo necesita para devolver la máscara predicha a su
            # tamaño original antes de evaluarla contra el ground truth.
            "original_size": (ancho_original, alto_original),
        }
        if self.keep_instances and etiquetas is not None:
            meta["instances"] = etiquetas

        return Sample(sample_id=self._ids[index], image=imagen, gt_mask=mascara, meta=meta)



    def sample_ids(self) -> list[str]:
        return list(self._ids)

    def _read_mask(self, path: Path) -> Mask:
        """Lee y binariza una máscara de referencia a bool (True = manzana)."""
        return as_mask(self._read_mask_labels(path))

    def _read_mask_labels(self, path: Path) -> np.ndarray:
        """
        Lee la máscara sin binarizar, conservando sus valores originales.

        Si el ground truth etiqueta cada manzana con un valor distinto, este
        array lo preserva; `as_mask` es quien después colapsa todo a booleano.
        """
        original_mask = _imread(path, cv2.IMREAD_UNCHANGED)
        if original_mask.ndim == 3:
            original_mask = original_mask[..., 0]
        return original_mask

    def __repr__(self) -> str:
        return (
            f"<DiskImageLoader {len(self)} muestras de {self.images_dir}"
            f"{' (sin máscaras)' if self.masks_dir is None else ''}>"
        )

