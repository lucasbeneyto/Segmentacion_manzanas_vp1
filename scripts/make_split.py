"""Genera y guarda la partición dev/test y los folds de validación cruzada.

Se ejecuta UNA VEZ al principio del proyecto. Produce dos ficheros, que se
versionan en el repositorio para que todo el equipo ajuste y evalúe
exactamente sobre las mismas imágenes:

    configs/split.json   dev (ajuste) | test (reservado)
    configs/folds.json   k folds {train, val} DENTRO de dev

Ambos repartos son POR BLOQUES CONTIGUOS de fotogramas; ver `data.splits` y
docs/decisiones.md.

Uso:
    python scripts/make_split.py --dev-ratio 0.8 --block-size 5 --k-folds 4 --seed 42
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
