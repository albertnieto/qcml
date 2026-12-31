# Does entanglement help a trained circuit?

**Entanglement** links qubits so that they cannot be described one by one.
Without it, a small circuit is easy to simulate on an ordinary computer. This
experiment asks whether it helps one classifier, the data re-uploading circuit,
which feeds the data several times between trained gates.

## The test

It was written down before the judged runs
([the full statement](https://github.com/albertnieto/qcml/blob/main/paper/experiments/ENTANGLEMENT_TEST.md)),
after a first run on other data had suggested a gain:

- the circuit with entangling gates against the same circuit without them, tuned
  in the same way;
- the 18 datasets that were not built for a quantum kernel and have at least four
  features (with fewer, the circuit has one qubit);
- new seeds (10 to 29), 200 samples;
- one two-sided Wilcoxon signed-rank test over the datasets, at 0.05; a mean
  difference below 3 points of accuracy counts as small.

## Result

| | |
| --- | ---: |
| Datasets where entangling gates give higher accuracy | 15 of 18 |
| Mean gain, in points of accuracy | 2.1 |
| Median gain | 1.1 |
| p-value | 0.0016 |

By the rule fixed in advance, entangling gates helped, and the gain is **small**.

- The mean depends on one dataset: `monk-2` gains 18.7 points, the other 17 gain
  1.1 on average.
- The circuits have at most three qubits and were simulated, so this shows no
  quantum advantage.
- In the same study a classical RBF kernel ranks better than the circuit.
- For the real datasets only the train and test splits were new.

## Repeat it

The script is
[`paper/experiments/networks.py`](https://github.com/albertnieto/qcml/blob/main/paper/experiments/networks.py),
and the numbers above are from the result files of
[commit d37a15d](https://github.com/albertnieto/qcml/blob/d37a15d/paper/data/networks_entanglement.csv)
(qcml 1.0.0).
