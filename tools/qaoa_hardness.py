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

"""QAOA on every instance family, over sizes and depths.

The numbers in the research page "How hard is an optimization instance?" come from::

    OMP_NUM_THREADS=1 python tools/qaoa_hardness.py run qaoa.csv
    python tools/qaoa_hardness.py table qaoa.csv
    OMP_NUM_THREADS=1 python tools/qaoa_hardness.py predict qaoa.csv
    OMP_NUM_THREADS=1 python tools/qaoa_hardness.py classical classical.csv
    OMP_NUM_THREADS=1 python tools/qaoa_hardness.py transfer transfer.csv

Depth ``p + 1`` is optimized with L-BFGS-B (they use BFGS) from two points, and
the lower energy is kept: the parameters of depth ``p`` stretched by the INTERP
rule of Zhou et al., arXiv:1812.01041v2, Eq. (B1), and the same parameters with
one layer of zeros added (own design: that layer does nothing, so more depth
never gives a worse energy). Depth 1 starts from three points (own choice).
Each instance uses its normalized cost.

``predict`` asks whether the measures of :mod:`qcml.hardness` rank instances of
one family and size the way QAOA with 5 layers does (own design).
``classical`` times simulated annealing on the same families, up to 20 qubits.

``transfer`` reaches sizes where optimizing every instance is too slow, and adds
noise (own design): the angles optimized on 12-qubit instances are reused on
other sizes and instances, without and with depolarizing noise.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from qcml.algorithms import qaoa
from qcml.algorithms.qaoa import qaoa_circuit
from qcml.backends import get_backend
from qcml.hardness import annealing_gap, measure, simulated_annealing
from qcml.instances import FAMILIES, generate
from qcml.noise import NoiseModel

#: Knapsack and the travelling salesman came later and have other sizes: only
#: ``classical`` includes them.
STUDIED = [f for f in FAMILIES if f not in ("knapsack", "traveling_salesman")]
SIZES = (8, 10, 12, 14, 16)
SEEDS = 10
DEPTHS = 5
FIELDS = ["family", "n", "seed", "p", "p_optimal", "ratio", "random"]


def interp(values: np.ndarray) -> np.ndarray:
    """``p`` angles to ``p + 1`` angles, Eq. (B1) of Zhou et al."""
    p = len(values)
    padded = np.concatenate([[0.0], values, [0.0]])
    i = np.arange(1, p + 2)
    return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]


#: Error rates after one- and two-qubit gates, and of readout.
NOISE = NoiseModel(depolarizing=0.001, two_qubit_depolarizing=0.01, readout=0.01)
#: Seeds of the instances that give the transferred angles: not evaluated.
DONORS = (100, 101, 102)


def study(family: str, n: int, seed: int) -> list[dict]:
    cost = generate(family, n, seed=seed).normalized()
    values = cost.diagonal()
    low, high = values.min(), values.max()
    optimal = np.isclose(values, low, rtol=0, atol=1e-12)
    rows, starts = [], [None]
    for p in range(1, DEPTHS + 1):
        results = [
            qaoa(cost, layers=p, initial_params=start, seed=0, shots=1)
            for start in starts
        ]
        result = min(results, key=lambda r: r.energy)
        rows.append(
            {
                "family": family,
                "n": n,
                "seed": seed,
                "p": p,
                "p_optimal": float(result.probabilities[optimal].sum()),
                # 1 at the optimum, 0 at the worst answer
                "ratio": float((high - result.energy) / (high - low)),
                "random": float(optimal.mean()),
            }
        )
        gammas, betas = result.params[:p], result.params[p:]
        starts = [
            np.concatenate([interp(gammas), interp(betas)]),
            np.concatenate([gammas, [0.0], betas, [0.0]]),
        ]
    return rows


def run(path: str, workers: int) -> None:
    jobs = [
        (family, n, seed)
        for n in SIZES
        for family in STUDIED
        if family != "market_split" or n == 10
        for seed in range(1 if family == "labs" else SEEDS)
    ]
    with open(path, "w", newline="") as file, ProcessPoolExecutor(workers) as pool:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        futures = [pool.submit(study, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            writer.writerows(future.result())
            file.flush()
            print(f"{done}/{len(jobs)}", flush=True)


#: Measure to the sign that makes a larger number mean harder.
SCORES = {
    "tts99": 1,
    "local_minima": 1,
    "descent_probability": -1,
    "annealing_gap": -1,
    "gap": -1,
    "random_probability": -1,
    "simulated_annealing": 1,
}


def scores(family: str, n: int, seed: int) -> dict:
    cost = generate(family, n, seed=seed).normalized()
    values = measure(cost)
    values["simulated_annealing"] = simulated_annealing(cost)["tts99"]
    if n <= 14:
        values["annealing_gap"] = annealing_gap(cost)
    return {"family": family, "n": n, "seed": seed} | {
        name: sign * values[name] for name, sign in SCORES.items() if name in values
    }


def predict(path: str, workers: int) -> None:
    data = pd.read_csv(path)
    deepest = data[data.p == DEPTHS][["family", "n", "seed", "p_optimal"]]
    jobs = deepest[["family", "n", "seed"]].itertuples(index=False, name=None)
    with ProcessPoolExecutor(workers) as pool:
        measured = pd.DataFrame(pool.map(scores, *zip(*jobs, strict=True)))
    both = deepest.merge(measured, on=["family", "n", "seed"])
    both["difficulty"] = -both.p_optimal
    rows = []
    for (family, n), group in both.groupby(["family", "n"]):
        for name in SCORES:
            part = group[[name, "difficulty", "p_optimal"]].dropna()
            if len(part) < 5 or part[name].nunique() < 2:
                continue
            top = part[part[name] == part[name].max()]
            median = part.p_optimal.median()
            rows.append(
                {
                    "family": family,
                    "n": n,
                    "measure": name,
                    "spearman": part[name].corr(part.difficulty, method="spearman"),
                    # ties for the highest score count in proportion
                    "top_is_hard": (top.p_optimal < median).mean(),
                }
            )
    result = pd.DataFrame(rows)
    by_measure = result.groupby("measure")
    print("Instances of one family and size: does the measure rank them as QAOA?")
    summary = by_measure[["spearman", "top_is_hard"]].mean()
    summary["positive"] = by_measure.spearman.apply(lambda x: (x > 0).mean())
    summary["groups"] = by_measure.size()
    print(summary.sort_values("spearman", ascending=False).round(2).to_string())
    print("\nMean rank correlation by family")
    families = result.pivot_table("spearman", "family", "measure")
    print(families.round(2).to_string())


def _has_size(family: str, n: int) -> bool:
    if family == "traveling_salesman":
        return n in (9, 16)
    if family == "market_split":
        return n in (10, 20)
    return n != 9


def classical_one(family: str, n: int, seed: int) -> dict:
    cost = generate(family, n, seed=seed).normalized()
    result = simulated_annealing(cost)
    return {"family": family, "n": n, "seed": seed} | result


def classical(path: str, workers: int) -> None:
    jobs = [
        (family, n, seed)
        for family in FAMILIES
        for n in (8, 9, 10, 12, 14, 16, 18, 20)
        if _has_size(family, n)
        for seed in range(1 if family == "labs" else 20)
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = pd.DataFrame(pool.map(classical_one, *zip(*jobs, strict=True)))
    rows.to_csv(path, index=False)
    median = rows.groupby(["family", "n"]).tts99.median()
    print("Simulated annealing: median sweeps for 99% success, by qubits")
    print(median.unstack().round(0).to_string())


def evaluate(family: str, n: int, seed: int, angles: np.ndarray, noise) -> float:
    """The chance that QAOA with these angles measures an optimal answer."""
    cost = generate(family, n, seed=seed).normalized()
    values = cost.diagonal()
    optimal = np.isclose(values, values.min(), rtol=0, atol=1e-12)
    circuit = qaoa_circuit(cost, DEPTHS).bind(angles)
    probabilities = get_backend("qcml").probabilities(circuit, noise=noise)
    return float(np.asarray(probabilities)[optimal].sum())


def angles_from_donors(family: str) -> np.ndarray:
    """Optimize on each donor; keep the angles that are best on all of them."""
    costs = [generate(family, 12, seed=seed).normalized() for seed in DONORS]
    candidates = []
    for cost in costs:
        starts, result = [None], None
        for p in range(1, DEPTHS + 1):
            result = min(
                (
                    qaoa(cost, layers=p, initial_params=start, seed=0, shots=1)
                    for start in starts
                ),
                key=lambda r: r.energy,
            )
            gammas, betas = result.params[:p], result.params[p:]
            starts = [np.concatenate([interp(gammas), interp(betas)])]
        candidates.append(result.params)
    backend = get_backend("qcml")

    def energy(angles: np.ndarray) -> float:
        total = 0.0
        for cost in costs:
            circuit = qaoa_circuit(cost, DEPTHS).bind(angles)
            total += float(backend.probabilities(circuit) @ cost.diagonal())
        return total

    return min(candidates, key=energy)


def transfer_one(family: str) -> list[dict]:
    angles = angles_from_donors(family)
    sizes = (10,) if family == "market_split" else (8, 10, 12, 14, 16, 18, 20)
    rows = []
    for n in sizes:
        for seed in range(1 if family == "labs" else 5):
            row = {"family": family, "n": n, "seed": seed}
            row["ideal"] = evaluate(family, n, seed, angles, None)
            if n <= 10:
                row["noisy"] = evaluate(family, n, seed, angles, NOISE)
            rows.append(row)
    return rows


def transfer(path: str, workers: int) -> None:
    families = [f for f in STUDIED if f != "market_split"]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for part in pool.map(transfer_one, families) for row in part]
    data = pd.DataFrame(rows)
    data.to_csv(path, index=False)
    median = data.groupby(["family", "n"])[["ideal", "noisy"]].median()
    print("Transferred angles, 5 layers: chance of an optimal answer, by qubits")
    print(median.ideal.unstack().round(4).to_string())
    print("\nWithout and with noise")
    print(median.dropna().round(4).to_string())


def table(path: str) -> None:
    data = pd.read_csv(path)
    median = data.groupby(["family", "p", "n"])[["p_optimal", "ratio"]].median()
    print("Chance of an optimal answer, 5 layers, by number of qubits")
    print(median.xs(5, level="p").p_optimal.unstack().round(4).to_string())
    print("\n12 qubits: chance of an optimal answer, by number of layers")
    print(median.xs(12, level="n").p_optimal.unstack().round(4).to_string())
    print("\n12 qubits: approximation ratio (1 best, 0 worst answer)")
    print(median.xs(12, level="n").ratio.unstack().round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", choices=["run", "table", "predict", "classical", "transfer"]
    )
    parser.add_argument("path", help="the CSV file of the results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "run":
        run(args.path, args.workers)
    elif args.command == "table":
        table(args.path)
    else:
        commands = {"predict": predict, "classical": classical, "transfer": transfer}
        commands[args.command](args.path, args.workers)
