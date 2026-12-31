"""How hard are the generated instances, for local search and for QAOA?

The sources of the families are in the research page on instance hardness.
"""

import numpy as np

from qcml.algorithms import qaoa
from qcml.hardness import annealing_gap, measure
from qcml.instances import FAMILIES, generate, list_families

print(list_families()[["evidence", "source"]].to_string())
# Knapsack and the travelling salesman use extra qubits and are left out below.
NAMES = [f for f in FAMILIES if f not in ("knapsack", "traveling_salesman")]

# Greedy descents from random starts needed to find the optimum (median).
# Market split exists at 10 and 20 variables only; LABS has one instance per size.
SIZES = (8, 10, 12, 14, 16)
print("\ndescents for 99% success, by number of qubits")
print(f"{'family':24s}" + "".join(f"{n:>8d}" for n in SIZES))
for name in NAMES:
    row = f"{name:24s}"
    for n in SIZES:
        if name == "market_split" and n != 10:
            row += f"{'-':>8s}"
            continue
        seeds = range(1 if name == "labs" else 20)
        tts = [measure(generate(name, n, seed=s).cost)["tts99"] for s in seeds]
        row += f"{np.median(tts):8.0f}"
    print(row, flush=True)

# QAOA on 10 qubits: chance of measuring an optimal answer (median).
print("\n10 qubits: chance of an optimal answer, and the annealing gap")
print(f"{'family':24s}{'random':>8s}{'p=1':>8s}{'p=3':>8s}{'gap':>8s}")
for name in NAMES:
    rows = []
    for seed in range(1 if name == "labs" else 5):
        instance = generate(name, 10, seed=seed)
        cost = instance.normalized()
        values = cost.diagonal()
        optimal = np.isclose(values, values.min(), rtol=0, atol=1e-12)
        chances = [optimal.mean()]
        for layers in (1, 3):
            result = qaoa(cost, layers=layers, seed=0)
            chances.append(result.probabilities[optimal].sum())
        rows.append([*chances, annealing_gap(cost)])
    random, one, three, gap = np.median(rows, axis=0)
    print(f"{name:24s}{random:8.4f}{one:8.4f}{three:8.4f}{gap:8.4f}", flush=True)
