# Hard optimization instances

`qcml.instances` makes optimization problems whose difficulty has a known reason,
and `qcml.hardness` measures a single one. An **instance** is one concrete
problem: this graph, these numbers. What the evidence for each family is, and how
QAOA does on it, is in the research page
[How hard is an optimization instance?](../research/instance-hardness.md).

## The generators

Each family is a function of the number of qubits and a seed. None needs extra
"slack" qubits: one variable is one qubit.

```python
from qcml.instances import generate, list_families

print(list_families())  # use case, kind of evidence, source

instance = generate("market_split", 10, seed=0)
instance.cost  # PauliSum to minimize
instance.optimum  # found by trying every answer
instance.data["A"], instance.data["b"]
```

The `evidence` column is `barrier` (proven limits for some algorithms), `empirical` (measured),
`worst-case` (NP-hardness only) or `control` (expected to be easy). Always include
a control: a method that looks good on hard families should be seen to behave
differently on easy ones.

QAOA takes the cost directly. Some costs have coefficients in the thousands, so
use the normalized one, which has the same best answers:

```python
from qcml.algorithms import qaoa

result = qaoa(instance.normalized(), layers=2)
```

To measure one instance, or to keep the hardest of many:

```python
from qcml.hardness import annealing_gap, hardest, measure

measure(instance.cost)  # optimal answers, local minima, descents needed, ...
annealing_gap(instance.cost)  # at most 14 qubits
hardest("maxcut_regular", 12, trials=50, keep=5, weighted=True)
```

Instances chosen with `hardest` are no longer typical ones, so the statements
about the family do not apply to them. Say how they were chosen.

No score predicts difficulty for every family. In our tests the number of
optimal answers was the best sign; the
[comparison](../research/instance-hardness.md#do-the-measures-predict-qaoa) says
where `annealing_gap` and `measure` work.

## Choosing by use case

| Use case | Family | Not covered |
| --- | --- | --- |
| Scheduling without conflicts, channel assignment | `maximum_independent_set` | |
| Balancing loads or groups | `number_partitioning` | |
| Allocation with equality constraints | `market_split` | |
| Signal design | `labs` | |
| Logic, verification, planning | `random_ksat` | |
| Clustering, layout | `maxcut_regular` | |
| Investment | `portfolio` | real market data, several periods |
| Solver benchmarks with a known answer | `wishart`, `xorsat_3regular` | |
| Routing, travelling salesman | | needs about `n^2` qubits for `n` places |
| Knapsack | | needs extra qubits for the capacity |

## Public instance collections

[QOBLIB](https://github.com/ZIB-AOPT/QOBLIB) holds ten problem classes chosen to
be difficult for classical solvers, with best known results. `qcml.qoblib`
reads the instances small enough to simulate: twelve market split instances with
20 variables and three graphs for independent sets with 17 to 28 nodes. The data
are licensed under CC BY 4.0, so cite QOBLIB when you use them.

```python
from qcml import qoblib

instance = qoblib.load("ms_03_050_002", download=True)  # one file from GitHub
instance.optimum  # 0.0: the equations have a solution
```

`qoblib.read_market_split`, `read_graph` and `read_qubo` read files you already
have, of any size. QOBLIB's low autocorrelation sequences are
`qcml.instances.labs`. The other classes (portfolio, routing and so on) need more
variables than can be simulated.

For MQLib, `qcml.mqlib.read_mqlib(path, "maxcut")` (or `"qubo"`) reads a file
you have downloaded; most of its instances are too large to simulate.
