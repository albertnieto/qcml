"""Rerun the Born machine experiment of Liu and Wang (arXiv:1804.04168, Sec. III A).

3x3 bars and stripes, depth 10, L-BFGS-B with exact gradients. The paper reports
a loss of 2.4e-7 and 99.9 % valid samples. About half an hour on a laptop CPU.

    python tools/reproduce_born_machine.py
"""

import numpy as np

from qcml.algorithms import QuantumCircuitBornMachine


def main() -> None:
    rows = (np.arange(8)[:, None] >> np.arange(2, -1, -1)) & 1
    images = [np.repeat(r[:, None], 3, axis=1).ravel() for r in rows]
    images += [np.repeat(r[None, :], 3, axis=0).ravel() for r in rows]
    data = np.unique(images, axis=0)
    model = QuantumCircuitBornMachine(depth=10, max_iterations=1500).fit(data)
    valid = model.probabilities()[data @ (2 ** np.arange(8, -1, -1))].sum()
    print(f"iterations {len(model.loss_history_) - 1}")
    print(f"loss {model.loss_history_[-1]:.2e} (paper 2.4e-07)")
    print(f"valid {valid:.4f} (paper 0.999)")


if __name__ == "__main__":
    main()
