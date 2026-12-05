"""Genera y guarda la partición dev/test y los folds de validación cruzada.

Se ejecuta UNA VEZ al principio del proyecto. Produce dos ficheros, que se
versionan en el repositorio para que todo el equipo ajuste y evalúe
exactamente sobre las mismas imágenes:

    configs/split.json   dev (ajuste) | test (reservado)
    configs/folds.json   k folds {train, val} DENTRO de dev

Ambos repartos son POR BLOQUES CONTIGUOS de fotogramas; ver `data.splits` y
docs/decisiones.md.

Los valores por defecto de los argumentos SON la configuración del proyecto
(80/20, bloques de 5, 4 folds, semilla 42): están razonados en
docs/decisiones.md. Si se cambia alguno, se documenta allí.

Uso:
    python scripts/make_split.py
    python scripts/make_split.py --dev-ratio 0.8 --block-size 5 --k-folds 4 --seed 42
    python scripts/make_split.py --force      # regenerar (ver aviso en --help)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera configs/split.json y configs/folds.json (una sola vez).",
    )
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/images"),
                        help="carpeta de imágenes (por defecto: %(default)s)")
    parser.add_argument("--masks-dir", type=Path, default=Path("data/raw/masks"),
                        help="carpeta de máscaras (por defecto: %(default)s)")
    parser.add_argument("--image-glob", default="*.png",
                        help="patrón de las imágenes (por defecto: %(default)s)")
    parser.add_argument("--mask-template", default="{stem}.png",
                        help="nombre de la máscara de cada imagen (por defecto: %(default)s)")
    parser.add_argument("--dev-ratio", type=float, default=0.8,
                        help="fracción de imágenes para dev (por defecto: %(default)s)")
    parser.add_argument("--block-size", type=int, default=5,
                        help="fotogramas contiguos por bloque (por defecto: %(default)s)")
    parser.add_argument("--k-folds", type=int, default=4,
                        help="folds dentro de dev; 0 = sin validación cruzada (por defecto: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                        help="semilla del barajado de bloques (por defecto: %(default)s)")
    parser.add_argument("--split-path", type=Path, default=Path("configs/split.json"),
                        help="dónde escribir el split dev/test (por defecto: %(default)s)")
    parser.add_argument("--folds-path", type=Path, default=Path("configs/folds.json"),
                        help="dónde escribir los folds (por defecto: %(default)s)")
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "sobrescribe los ficheros si ya existen. OJO: regenerar la partición "
            "después de haber ajustado parámetros puede meter en test imágenes "
            "que se usaron para ajustar, e invalida los resultados anteriores."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _generar(args)
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _generar(args: argparse.Namespace) -> int:
    from apple_seg.data.loader import DiskImageLoader
    from apple_seg.data.splits import block_kfold, random_split, save_folds, save_split

    dev_ratio, block_size, seed = args.dev_ratio, args.block_size, args.seed
    k_folds = args.k_folds or None  # 0 -> sin validación cruzada
    split_path, folds_path = args.split_path, args.folds_path

    destinos = [split_path] + ([folds_path] if k_folds else [])
    existentes = [ruta for ruta in destinos if ruta.exists()]
    if existentes and not args.force:
        raise FileExistsError(
            f"Ya existe {', '.join(map(str, existentes))}. La partición se genera UNA vez y "
            f"se versiona; regenerarla a mitad de proyecto invalida lo ajustado hasta ahora. "
            f"Si de verdad quieres hacerlo, usa --force y documéntalo en docs/decisiones.md."
        )

    # El loader se usa solo para obtener los identificadores: así el split
    # contiene exactamente las muestras que el pipeline va a cargar, con el
    # mismo emparejamiento imagen-máscara. No lee ninguna imagen (lectura
    # perezosa). `limit` y `resize` se ignoran a propósito: la partición
    # siempre cubre el dataset completo.
    loader = DiskImageLoader(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        image_glob=args.image_glob,
        mask_template=args.mask_template,
    )
    ids = loader.sample_ids()

    split = random_split(ids, dev_ratio=dev_ratio, seed=seed, block_size=block_size)
    folds = block_kfold(split["dev"], k=k_folds, block_size=block_size, seed=seed) if k_folds else None

    save_split(split, split_path)
    if folds is not None:
        save_folds(folds, folds_path)

    _informe(ids, split, folds, dev_ratio, block_size, seed, split_path, folds_path)
    return 0


def _tramos(seleccion: list[str], todos: list[str]) -> str:
    """Resume una selección de ids como tramos contiguos: 'img_010..img_014, img_030..img_034'.

    La contigüidad se mide sobre el orden del dataset completo, que es el
    orden del recorrido del vídeo.
    """
    posicion = {sid: i for i, sid in enumerate(sorted(todos))}
    indices = sorted(posicion[s] for s in seleccion)
    orden = sorted(todos)
    tramos, inicio = [], indices[0]
    for actual, siguiente in zip(indices, indices[1:] + [None]):
        if siguiente != actual + 1:
            tramos.append(orden[inicio] if inicio == actual else f"{orden[inicio]}..{orden[actual]}")
            inicio = siguiente
    return ", ".join(tramos)


def _informe(ids, split, folds, dev_ratio, block_size, seed, split_path, folds_path) -> None:
    """Imprime lo generado. Es el resumen que se copia a la memoria."""
    print(f"{len(ids)} muestras | dev_ratio={dev_ratio} | block_size={block_size} | seed={seed}")
    print(f"\n{split_path}")
    print(f"  dev  ({len(split['dev']):3d}): {_tramos(split['dev'], ids)}")
    print(f"  test ({len(split['test']):3d}): {_tramos(split['test'], ids)}")
    if folds is None:
        print("\nSin validación cruzada (--k-folds 0): no se genera fichero de folds.")
        return
    print(f"\n{folds_path}")
    for i, fold in enumerate(folds):
        print(
            f"  fold {i}: train={len(fold['train']):3d}  val={len(fold['val']):3d}  "
            f"val = {_tramos(fold['val'], ids)}"
        )
    print("\nVersiona ambos ficheros: git add", split_path, folds_path)


if __name__ == "__main__":
    raise SystemExit(main())
