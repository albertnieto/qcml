# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rerun the reference benchmark and compare with the saved scores.

    python tools/check_reference.py                       # everything
    python tools/check_reference.py --datasets moons      # a part

A test part has 25 samples, so one sample is 0.04 of accuracy. Small differences
can come from other library versions or processors; the script lists every run
that differs by more than ``--tolerance`` and exits with 1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qcml.bench import load_experiment, load_results, run_benchmark

FOLDER = Path(__file__).resolve().parent.parent / "benchmarks"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", help="only these models")
    parser.add_argument("--datasets", nargs="+", help="only these datasets")
    parser.add_argument("--seeds", type=int, nargs="+", help="only these seeds")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args(argv)

    options = load_experiment(FOLDER / "reference.toml")
    for key, chosen in (("models", args.models), ("datasets", args.datasets)):
        if chosen is not None:
            unknown = sorted(set(chosen) - set(options[key]))
            if unknown:
                parser.error(f"not in the reference: {unknown}")
            options[key] = {k: v for k, v in options[key].items() if k in chosen}
    if args.seeds is not None:
        options["seeds"] = args.seeds

    now = run_benchmark(**options)
    saved = load_results(FOLDER / "reference_results.csv")
    both = now.merge(
        saved, on=["model", "dataset", "seed"], suffixes=("", "_saved"), how="left"
    )
    different = both[
        ~((both["test_score"] - both["test_score_saved"]).abs() <= args.tolerance)
    ]
    sys.stdout.write(f"{len(both)} runs, {len(different)} differ\n")
    if len(different):
        columns = ["model", "dataset", "seed", "test_score", "test_score_saved"]
        sys.stdout.write(different[columns].to_string(index=False) + "\n")
    return 1 if len(different) else 0


if __name__ == "__main__":
    raise SystemExit(main())
