"""Reproducible benchmark runner for Real-Time Multimodal Assistant."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.latency_profiler import run_profiler


def main() -> None:
    asyncio.run(run_profiler())
    results_path = ROOT / "benchmarks" / "results.json"
    print(results_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
