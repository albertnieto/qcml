"""Rerun Table I of Fujii and Nakajima (arXiv:1602.08159): NARMA with 6 qubits.

The straight-line fit ("LR") has no randomness and should match the paper. The
reservoir depends on the random couplings, which the paper does not list.

    python tools/reproduce_reservoir.py
"""

import numpy as np

from qcml.algorithms import QuantumReservoir
from qcml.algorithms.reservoir import narma, nmse

PAPER = {  # order: (LR, V=1, V=2, V=5, V=10)
    2: (1.7e-5, 1.0e-5, 4.7e-6, 1.7e-7, 4.9e-8),
    5: (3.0e-3, 4.6e-4, 7.1e-5, 2.8e-5, 7.6e-6),
    10: (2.6e-3, 2.0e-4, 9.2e-5, 3.0e-5, 1.3e-5),
    15: (2.7e-3, 6.7e-4, 3.1e-4, 1.2e-4, 4.0e-5),
    20: (2.3e-3, 1.2e-3, 2.6e-4, 1.3e-4, 3.8e-5),
}


def main() -> None:
    k = np.arange(5000)
    waves = [np.sin(2 * np.pi * f * k / 100) for f in (2.11, 3.73, 4.11)]
    s = 0.1 * (np.prod(waves, axis=0) + 1)
    targets = np.stack([narma(s, order) for order in PAPER], axis=1)
    train, test = slice(1000, 4000), slice(4000, 5000)
    line = np.stack([np.ones_like(s), s], axis=1)
    found = {"LR": line @ np.linalg.lstsq(line[train], targets[train], rcond=None)[0]}
    for nodes in (1, 2, 5, 10):
        model = QuantumReservoir(virtual_nodes=nodes).fit(
            s[:4000] / 0.2, targets[:4000]
        )
        found[f"V={nodes}"] = model.predict(s / 0.2)
    print("task     " + "".join(f"{name:>20}" for name in found))
    for column, (order, paper) in enumerate(PAPER.items()):
        row = [
            f"{nmse(targets[test, column], p[test, column]):.1e} ({q:.1e})"
            for p, q in zip(found.values(), paper, strict=True)
        ]
        print(f"NARMA{order:<4}" + "".join(f"{text:>20}" for text in row))
    print("in brackets: the paper")


if __name__ == "__main__":
    main()
