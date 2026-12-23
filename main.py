"""Анализ показаний датчиков в промышленном цехе: фон, помеха или пожар.

Использование:
    python main.py                — все этапы по порядку
    python main.py eda rules      — только выбранные

Этапы: prepare → eda → clustering → rules → classify → events.
"""

import argparse
import time

import classify
import clustering
import config as c
import dataset
import eda
import events
import rules

STAGES = {
    "prepare": dataset.prepare,
    "eda": eda.run,
    "clustering": clustering.run,
    "rules": rules.run,
    "classify": classify.run,
    "events": events.run,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="*", help=f"этапы: {', '.join(STAGES)}")
    names = parser.parse_args().stages or list(STAGES)
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        parser.error(f"неизвестные этапы: {unknown}")
    c.WORK.mkdir(exist_ok=True)
    c.RESULTS.mkdir(exist_ok=True)
    for name in names:
        print(f"=== {name}: {STAGES[name].__doc__.strip()}", flush=True)
        start = time.perf_counter()
        STAGES[name]()
        print(f"    готово за {time.perf_counter() - start:.0f} с", flush=True)


if __name__ == "__main__":
    main()
