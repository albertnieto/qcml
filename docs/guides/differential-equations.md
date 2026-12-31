# Differential equations

A **differential equation** describes a function by how fast it changes. For
example: "the amount falls at a speed of twice what is left". Written with `f'`
for the speed of change, that is `f' = -2 f`, and with a start value `f(0) = 1`
it has one answer.

In qcml you write the equation as the part that must be zero, here `df + 2 * f`,
and a solver adjusts a quantum model until it is (almost) zero at the points you
choose.

```python
import numpy as np

from qcml.algorithms.differential import KernelODESolver

solver = KernelODESolver().solve(
    lambda x, f, df: df + 2 * f,  # zero when the equation holds
    x0=0.0,
    f0=1.0,  # the start value: f(0) = 1
    points=np.linspace(0, 1, 15),
)
print(solver.predict([0.5]))  # the exact answer is exp(-1) = 0.3679
print(solver.derivative([0.5]))  # how fast it changes there
print(solver.residual_)  # how far from zero the equation still is
```

## Two solvers

| Solver | What is adjusted | Good for |
| --- | --- | --- |
| `KernelODESolver` | A few weights of a [quantum kernel](encodings.md) | First-order equations; fast |
| `CircuitODESolver` | The angles of a circuit | Also second-order equations; slower |

A *second-order* equation also uses how fast the speed changes, `d2f`. It needs
two start values, the value and the speed. A swinging pendulum with small swings
is an example:

`CircuitODESolver` needs `pip install "qcml[pennylane]"`.

```python
from qcml.algorithms.differential import CircuitODESolver

swing = CircuitODESolver().solve(
    lambda x, f, df, d2f: d2f + 4 * f,
    x0=0.0,
    f0=[1.0, 0.0],  # start at 1, not moving
    points=np.linspace(0, 2, 20),
)
print(swing.predict([1.0]))  # the exact answer is cos(2) = -0.416
print(swing.residual_)  # small, even if a "did not converge" warning appeared
```

For maths inside the equation use `jax.numpy` (for example `jnp.cos(x)`).

## How much to trust it

- The answer is an **approximation**. On simple equations with known answers,
  the tests find errors below 0.01.
- `residual_` tells how well the equation is met at your points, not between
  them. Use more points if in doubt.
- A warning that the solver did not converge means: check `residual_`.
- Predictions are refused far outside the interval of your points.
- For real work, a classical solver such as `scipy.integrate.solve_ivp` is much
  faster and more exact. These solvers are for studying what quantum models can
  do.
