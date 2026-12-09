"""Lectura de imágenes y máscaras del dataset.

El cargador busca las parejas y devuelve objetos `Sample` con la imagen BGR
en `uint8` y la máscara en `bool`. La lectura del dataset se hace aquí.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from apple_seg.core.types import Mask, Sample, as_mask

def _imread(path: Path, flags: int) -> np.ndarray:
    """Lee una imagen de `path` con el modo de lectura `flags` de OpenCV.

    Si `imread` devuelve `None`, intenta decodificar el fichero desde sus bytes.
    Lanza `OSError` si no puede leer la imagen.
    """

    image = cv2.imread(str(path), flags) 
    # La lectura por bytes también funciona con rutas que incluyen caracteres no ASCII
    if image is None:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size:
            image = cv2.imdecode(data, flags)
    if image is None:
        raise OSError(f"No se pudo leer la imagen: {path}")
    return image

class ImageLoader(ABC):
    """Interfaz para recorrer las muestras o pedirlas por índice.

    Los identificadores permiten guardar y volver a cargar las mismas particiones.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Número de muestras disponibles."""

    @abstractmethod
    def __getitem__(self, index: int) -> Sample:
        """Devuelve la muestra en la posición `index`, con imagen y máscara normalizadas."""

    @abstractmethod
    def sample_ids(self) -> list[str]:
        """Lista de identificadores, en el mismo orden que la indexación."""

    def __iter__(self) -> Iterator[Sample]:
        for i in range(len(self)):
            yield self[i]

    def index_of(self, sample_id: str) -> int:
        """Devuelve el índice de una muestra. Lanza `KeyError` si el id no existe.

        Las particiones guardan ids, no posiciones. El mapa se crea una vez
        porque las muestras del cargador no cambian.
        """
        # Índice por identificador, guardado para las siguientes busquedas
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
    """Lee las imágenes y sus máscaras desde disco.

    Al principio guardamos solo las rutas. Leemos la imagen y la máscara cuando
    pedimos la muestra. Así podemos cargar una muestra una vez y usarla para
    probar varias combinaciones.

    Args:
        images_dir: Carpeta de imágenes originales.
        masks_dir: Carpeta de máscaras de referencia. Con `None` solo se leen imágenes.
        image_glob: Patrón de búsqueda de imágenes.
        mask_template: Plantilla del nombre de la máscara. Por ejemplo, con
            `"{stem}_mask.png"`, a `foto.jpg` le corresponde `foto_mask.png`.
        resize: Tamaño opcional `(ancho, alto)`. La máscara se redimensiona con
            vecino más cercano para mantener sus valores.
        limit: Número máximo de muestras después de ordenar las rutas.
        keep_instances: Si cada manzana tiene un número distinto en la máscara,
            podemos guardarlo en `meta["instances"]`. Por defecto no se guarda
            para ahorrar memoria.

    Raises:
        NotADirectoryError: Falta alguna de las carpetas indicadas.
        FileNotFoundError: No hay imágenes que coincidan con el patrón o faltan máscaras.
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

        # Comprobacion de las carpetas
        if not self.images_dir.is_dir():
            raise NotADirectoryError(f"No existe la carpeta de imágenes: {self.images_dir}")
        if self.masks_dir is not None and not self.masks_dir.is_dir():
            raise NotADirectoryError(f"No existe la carpeta de máscaras: {self.masks_dir}")

        # Ordenamos las rutas para que los índices no dependan del orden de los ficheros
        rutas_imagen = sorted(p for p in self.images_dir.glob(image_glob) if p.is_file())
        if not rutas_imagen:
            raise FileNotFoundError(f"Ninguna imagen coincide con '{image_glob}' en {self.images_dir}")

        # Emparejado imagen - máscara
        # El nombre de la máscara sale de la plantilla y del nombre base de la imagen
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

        # Si faltan máscaras, mostramos algunos nombres para revisar la plantilla
        # Se comprueban todas las parejas antes de aplicar el límite
        if sin_mascara:
            muestra = ", ".join(sin_mascara[:5])
            raise FileNotFoundError(
                f"Faltan {len(sin_mascara)} máscaras en {self.masks_dir} "
                f"(p. ej.: {muestra}). Revisa `mask_template` en la configuración: "
                f"ahora vale '{mask_template}'."
            )

        # Límite de muestras e identificadores sin extension para las particiones
        if limit is not None:
            self._pares = self._pares[:limit]

        self._ids = [ruta_imagen.stem for ruta_imagen, _ in self._pares]
        
    def __len__(self) -> int:
        return len(self._pares)

    def __getitem__(self, index: int) -> Sample:
        """Lee la muestra y devuelve la imagen, la máscara y sus datos de origen.

        Admite índices negativos. Lanza `IndexError` si el índice está fuera
        de rango y `ValueError` si la imagen y la máscara tienen tamaños distintos.
        """
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Índice fuera de rango: {index} (hay {len(self)} muestras)")

        # Carga de la imagen al pedir la muestra
        ruta_imagen, ruta_mascara = self._pares[index]
        imagen = _imread(ruta_imagen, cv2.IMREAD_COLOR)  # BGR uint8, 3 canales
        alto_original, ancho_original = imagen.shape[:2]

        # Comprobamos el tamaño de la máscara antes de pasarla a booleano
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

        # Redimensionado de la pareja al mismo tamaño
        if self.resize is not None:
            ancho, alto = self.resize
            imagen = cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA)
            if mascara is not None:
                # Vecino más cercano para no mezclar los valores de la máscara ni las etiquetas
                mascara = as_mask(
                    cv2.resize(mascara.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST)
                )
                if etiquetas is not None:
                    etiquetas = cv2.resize(etiquetas, (ancho, alto), interpolation=cv2.INTER_NEAREST)

        meta: dict = {
            "image_path": str(ruta_imagen),
            "mask_path": str(ruta_mascara) if ruta_mascara is not None else None,
            # Tamaño antes del redimensionado para poder recuperar la escala original
            "original_size": (ancho_original, alto_original),
        }
        # Etiquetas de instancia aparte de la máscara booleana, solo si se piden
        if self.keep_instances and etiquetas is not None:
            meta["instances"] = etiquetas

        return Sample(sample_id=self._ids[index], image=imagen, gt_mask=mascara, meta=meta)



    def sample_ids(self) -> list[str]:
        return list(self._ids)

    def _read_mask(self, path: Path) -> Mask:
        """Lee y binariza una máscara de referencia a bool (True = manzana)."""
        return as_mask(self._read_mask_labels(path))

    def _read_mask_labels(self, path: Path) -> np.ndarray:
        """Lee las etiquetas sin convertirlas a booleano.

        Así se conservan los valores distintos cuando la referencia tiene
        una etiqueta por manzana. La conversión a `bool` se hace con `as_mask`.
        """
        original_mask = _imread(path, cv2.IMREAD_UNCHANGED)
        # Si hay varios canales, se toma el primero sin mezclar valores de etiqueta
        if original_mask.ndim == 3:
            original_mask = original_mask[..., 0]
        return original_mask

    def __repr__(self) -> str:
        return (
            f"<DiskImageLoader {len(self)} muestras de {self.images_dir}"
            f"{' (sin máscaras)' if self.masks_dir is None else ''}>"
        )

