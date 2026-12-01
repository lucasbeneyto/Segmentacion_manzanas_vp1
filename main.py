"""Punto de entrada del proyecto: define los experimentos y lanza el pipeline.

Un experimento es una función que devuelve las listas de componentes a
comparar. Para añadir uno: escribe la función y regístrala en EXPERIMENTOS.

Uso desde la terminal (desde la raíz del repositorio):
    python main.py ejemplo                         # validación cruzada en dev
    python main.py ejemplo --limit 5               # prueba rápida de que todo encaja
    python main.py ejemplo --fase test --ganador baseline+umbral_fijo

Uso desde un notebook:
    from main import main
    main("ejemplo", limit=5)

Metodología: primero `--fase cv` para comparar configuraciones (mira `val`,
nunca `test`). Cuando la elección está cerrada, UNA ejecución de
`--fase test` con la combinación ganadora. Ver README, sección 6.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from apple_seg.evaluation.EJEMPLO_metrica import EjemploMetrica, EjemploMetricaDeError  # noqa: E402
from apple_seg.pipeline import cross_validate, final_test  # noqa: E402
from apple_seg.preprocessing import Chain  # noqa: E402
from apple_seg.preprocessing.EJEMPLO_preprocesador import EjemploPreprocesador  # noqa: E402
from apple_seg.segmentation.EJEMPLO_segmentador import (  # noqa: E402
    EjemploRefinador,
    EjemploSegmentador,
    EjemploSegmentadorConAjuste,
)


# --------------------------------------------------------------- experimentos


def experimento_ejemplo() -> dict:
    """EJEMPLO: 2 preprocesadores x 2 segmentadores x 2 métricas = 4 combinaciones.

    Usa solo las plantillas `EJEMPLO_*`; sustitúyelas por los métodos reales
    según se vayan implementando.
    """
    return {
        "preprocesadores": [
            Chain([], name="baseline"),  # obligatorio: sin preprocesar, para medir la mejora
            Chain(
                [EjemploPreprocesador(delta=20), EjemploPreprocesador(delta=-10)],
                name="ejemplo_dos_pasos",
            ),
        ],
        "segmentadores": [
            EjemploSegmentador(umbral=150, refiner=EjemploRefinador(ksize=5), name="umbral_fijo"),
            EjemploSegmentadorConAjuste(percentil=10.0, name="umbral_ajustado"),
        ],
        "metricas": [EjemploMetrica(), EjemploMetricaDeError()],
    }


EXPERIMENTOS = {
    "ejemplo": experimento_ejemplo,
}


# ---------------------------------------------------------------------- main


def main(
    experimento: str = "ejemplo",
    fase: str = "cv",
    ganador: str | None = None,
    limit: int | None = None,
) -> int:
    """Lanza un experimento.

    Args:
        experimento: Clave de EXPERIMENTOS.
        fase: "cv" (validación cruzada en dev) o "test" (medida final).
        ganador: Solo con fase="test": "<preprocesador_id>+<segmentador_id>",
            tal como aparece en la tabla de validación cruzada.
        limit: Solo con fase="cv": usa N muestras por partición (prueba rápida).
    """
    if experimento not in EXPERIMENTOS:
        raise ValueError(f"Experimento desconocido '{experimento}'. Disponibles: {sorted(EXPERIMENTOS)}")
    componentes = EXPERIMENTOS[experimento]()

    if fase == "cv":
        cross_validate(experimento, **componentes, limit=limit)
        return 0

    if fase == "test":
        if not ganador or ganador.count("+") != 1:
            raise ValueError("La fase test necesita --ganador <preprocesador_id>+<segmentador_id>.")
        pre_id, seg_id = ganador.split("+")
        preprocesador = _por_id(componentes["preprocesadores"], pre_id, "preprocesador")
        segmentador = _por_id(componentes["segmentadores"], seg_id, "segmentador")
        final_test(f"{experimento}_test", preprocesador, segmentador, componentes["metricas"])
        return 0

    raise ValueError(f"Fase desconocida '{fase}': usa 'cv' o 'test'.")


def _por_id(componentes: list, id_: str, tipo: str):
    for componente in componentes:
        if componente.id == id_:
            return componente
    raise ValueError(f"No hay ningún {tipo} con id '{id_}'. Disponibles: {[c.id for c in componentes]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lanza un experimento del proyecto.")
    parser.add_argument("experimento", choices=sorted(EXPERIMENTOS))
    parser.add_argument("--fase", choices=("cv", "test"), default="cv")
    parser.add_argument("--ganador", help="solo con --fase test: <preprocesador_id>+<segmentador_id>")
    parser.add_argument("--limit", type=int, help="solo con --fase cv: N muestras por partición")
    args = parser.parse_args()
    raise SystemExit(main(args.experimento, args.fase, args.ganador, args.limit))
