"""Rebuild everything from the pinned sources: python -m ucl_predictor.pipeline"""

from __future__ import annotations

import time

from ucl_predictor.data import domestic, fetch, parse, process
from ucl_predictor.evaluation import experiments, figures
from ucl_predictor.features import build
from ucl_predictor.models import train

STEPS = [
    ("fetch UCL", fetch.main, []),
    ("fetch domestic", domestic.main, []),
    ("parse", parse.main, ["--out", "data/processed/matches.parquet"]),
    ("clean", process.main, []),
    ("features", build.main, []),
    ("train", train.main, ["--final-test"]),
    ("experiments", experiments.main, []),
]


def main() -> int:
    for name, step, args in STEPS:
        start = time.perf_counter()
        print(f"\n=== {name}")
        if step(args):
            raise SystemExit(f"Step failed: {name}")
        print(f"=== {name} done in {time.perf_counter() - start:.0f}s")
    return figures.main()


if __name__ == "__main__":
    raise SystemExit(main())
