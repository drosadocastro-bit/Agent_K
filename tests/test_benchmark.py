from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "measure_accuracy.py"


def _load():
    spec = importlib.util.spec_from_file_location("measure_accuracy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_results_match_committed_results() -> None:
    assert _load().main(["--check"]) == 0
