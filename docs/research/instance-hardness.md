# How hard is an optimization instance?

An **instance** is one concrete problem: this graph, these numbers. Before an
algorithm such as QAOA (a quantum method for optimization) is compared with a
classical one, it helps to know whether the instances are difficult at all. This
page reviews how the literature decides that, and measures it for the families in
`qcml.instances`. How to use the generators is in the
[guide](../guides/instance-hardness.md). Knapsack and routing need extra qubits; their formulations
follow Lucas [40]. Public collections of instances are
QOBLIB [24] and MQLib [41].

## The short answer

- **No theorem says that one finite instance is hard.** For any single instance
  there is an algorithm that just prints its answer. Theory is about *families*
  of instances and how the running time grows with the size.
- **At the sizes we can simulate, everything is solved by trying every answer.**
  20 qubits are about a million answers. "Hard" at this size can only mean:
  drawn from a family with a known reason to be hard when it grows, or harder
  than other instances of the same size.
- **Hard for QAOA is not the same as hard.** Some problems that a shallow QAOA
  provably fails on are easy for classical algorithms, and the reverse happens
  too.

So every claim should say which of the kinds of evidence below it rests on, and
report how the result changes with the size.

## Kinds of evidence, strongest first

### 1. Worst-case complexity: rigorous, but not about your instance

MaxCut, the ground state of a spin glass, partitioning and satisfiability are
**NP-hard**: no efficient algorithm solves *every* instance, unless P = NP
(Garey, Johnson and Stockmeyer [1]; Barahona [2]). For MaxCut even a good
approximation is NP-hard: above 16/17 of the best cut (Håstad [3]). The
classical algorithm of Goemans and Williamson [4] guarantees 0.878, and that is
the best possible if the Unique Games Conjecture holds (Khot et al. [5]).

This proves nothing about random instances. Most random instances of an NP-hard
problem can be easy.

### 2. Barriers for classes of algorithms on random instances

The strongest rigorous statements about *typical* instances. They do not rule
out every algorithm, only named classes, and only as the size tends to infinity.

The main tool is the **overlap gap property** (OGP, Gamarnik [6]): any two very
good answers are either almost the same or very different, with nothing in
between. Algorithms whose output changes little when the input or the start
changes little ("stable" or "local" algorithms) cannot cross that gap.

- **Independent sets in sparse random graphs of large average degree.** A greedy method reaches half of
  the largest set; no efficient method is known to do better, and Metropolis
  sampling needs exponential time beyond that point (Coja-Oghlan and Efthymiou
  [7]). Local algorithms are provably limited (Gamarnik and Sudan [8]).
- **Number partitioning.** The OGP holds, so stable algorithms and a natural
  Markov chain fail to find near-optimal splits (Gamarnik and Kızıldağ [9]).
  The best efficient algorithm is far from the optimum.
- **Planted clique.** The Sum-of-Squares hierarchy of relaxations fails (Barak
  et al. [10]). qcml has no generator for it: the interesting sizes are far
  beyond simulation.

A **phase transition** is a related but weaker signal: as a parameter grows,
random instances switch from solvable to unsolvable, and solvers are slowest at
the switch. For satisfiability this was long taken as the explanation of
hardness; for large clauses, algorithms in fact stall much earlier (Gamarnik
[6]). The location of the switch is proven for large clauses (Ding, Sly and Sun
[11]), but a proven threshold is not a proof of hardness.

For number partitioning the transition is sharp and simple. With `n` numbers of
`b` bits, write `kappa = b / n`. Above `kappa_c = 1 - ln(pi n / 6) / (2 n ln 2)`
there is typically no perfect split and search takes exponential time; below it
there are very many (Mertens [12]; rigorous analysis by Borgs, Chayes and
Pittel [13]).

### 3. Proven limits of QAOA

These are about the quantum algorithm, not about the problem. QAOA with `p`
layers only sees the neighbourhood within distance `p` of each term.

- On 3-regular graphs, one layer guarantees 0.6924 of the best cut (Farhi,
  Goldstone and Gutmann [14]) and two layers 0.7559 (Wurtz and Love [15]).
- While `p` is below a constant times `log n`, QAOA cannot exceed 0.854 of the
  largest independent set on random graphs of large degree (Farhi, Gamarnik and
  Gutmann [16]).
- In the same regime it reaches only 1/2 of the best cut on random *bipartite*
  graphs of large degree (Farhi et al. [17]), although cutting a bipartite graph
  is trivial classically.
- For some MaxCut instances the Goemans-Williamson algorithm beats QAOA at every
  fixed depth (Bravyi et al. [18]); simple local classical algorithms beat two
  layers on graphs without short cycles (Marwaha [19]; Barak and Marwaha [20]).
- At fixed depth it stays away from the optimum on spin models with an even number, 4 or more, of
  spins per term and on the matching XORSAT problems (Basso et al. [21]); Chou
  et al. [22] extend this to logarithmic depth.
- With fixed depth, performance drops as the number of constraints per variable
  grows (Akshay et al. [23]).

These limits need large `n`. A simulation with 10 to 20 qubits sees the whole
graph after a few layers, so **they do not show up in small experiments**.

### 4. Measured difficulty

No proof, but careful studies of the running time.

| Family | What was measured |
| --- | --- |
| Market split (equations with bits) | branch and bound struggles at tens of variables; with LABS, the problem class of QOBLIB that is hard at the smallest sizes [24] |
| LABS (sequences with low autocorrelation) | exact search takes about `1.73^n` [25]; the best heuristic about `1.34^n` [24]; QAOA with fixed angles scaled better than branch and bound up to 40 qubits [26] |
| 3-regular 3-XORSAT | a "golf course" landscape where local search takes exponential time, though Gaussian elimination solves it at once [27] |
| Wishart planted spin glass | a parameter moves instances from easy to hard and back [28] |
| Random k-SAT at the threshold | QAOA with about 14 layers matched the scaling of the best classical solver tested, for 8-SAT [29] |
| MaxCut with random weights | some instances have tiny gaps and need very slow annealing; optimized QAOA can get round this [30] |
| 0-1 knapsack | small instances that are hard for the best solvers can be built (Pisinger [31]; Jooken et al. [32]; Smith-Miles et al. [33]) |

A **planted** instance is built around an answer chosen in advance, so the
optimum is known at any size. Besides the Wishart and XORSAT constructions,
frustrated loops [34] and the collection of methods in Chook [35] do this.

### Easy cases worth knowing

- **Sherrington-Kirkpatrick** (all pairs coupled at random) is a classic spin
  glass, but near-optimal answers are found in polynomial time (Montanari [36],
  assuming a widely believed conjecture; see also [37]).
- **MaxCut on random graphs of large degree** behaves like that model (Dembo,
  Montanari and Sen [38]).

### Judging single instances

Studies that compare instances of one size use measured features: how long a
reference solver takes, and properties of the landscape (Smith-Miles and Lopes
[39]). No feature is a definition of hardness, and it depends on the solver.

## What they give at small sizes

From `examples/10_instance_hardness.py`, medians over 20 seeds. The number is
how often a greedy search (flip the best bit until nothing helps) must restart
to find the optimum with 99% probability:

| Family | 8 | 10 | 12 | 14 | 16 qubits |
| --- | ---: | ---: | ---: | ---: | ---: |
| number_partitioning | 30 | 84 | 284 | 898 | 2535 |
| wishart | 18 | 56 | 99 | 285 | 933 |
| portfolio | 36 | 74 | 163 | 350 | 690 |
| xorsat_3regular | 55 | 94 | 135 | 217 | 305 |
| labs (one instance per size) | 2 | 6 | 59 | 19 | 89 |
| random_ksat | 7 | 13 | 14 | 20 | 20 |
| maximum_independent_set | 4 | 5 | 7 | 8 | 11 |
| maxcut_regular | 2 | 3 | 6 | 7 | 13 |
| sherrington_kirkpatrick | 5 | 6 | 9 | 7 | 10 |

And for QAOA at 10 qubits (medians over 5 seeds): the chance of measuring an
optimal answer, and the annealing gap.

| Family | random guess | 1 layer | 3 layers | gap |
| --- | ---: | ---: | ---: | ---: |
| maxcut_regular | 0.0059 | 0.1257 | 0.5283 | 1.3764 |
| random_ksat | 0.0029 | 0.0401 | 0.2017 | 0.5192 |
| maximum_independent_set | 0.0039 | 0.0341 | 0.1540 | 0.2975 |
| sherrington_kirkpatrick | 0.0020 | 0.0345 | 0.1320 | 0.2150 |
| labs | 0.0391 | 0.0907 | 0.0604 | 0.7341 |
| xorsat_3regular | 0.0010 | 0.0158 | 0.0335 | 0.2053 |
| wishart | 0.0020 | 0.0057 | 0.0139 | 0.0027 |
| number_partitioning | 0.0020 | 0.0042 | 0.0058 | 0.0000 |
| market_split | 0.0010 | 0.0024 | 0.0042 | 0.0002 |
| portfolio | 0.0010 | 0.0024 | 0.0040 | 0.0094 |

(The gap shown as 0.0000 is positive but below 0.00005.)

Read these with care:

- Regular unweighted MaxCut, the usual QAOA test, is among the easiest families
  here. Good results on it say little.
- Partitioning, market split and portfolio have large or very uneven
  coefficients (the portfolio constraint is a penalty). That alone makes QAOA
  angles hard to find; it is a property of this formulation as much as of the
  problem.
- LABS jumps between sizes because each size is a single instance.
- A few sizes up to 16 do not establish a growth rate.

## QAOA over sizes and depths

From `tools/qaoa_hardness.py`: QAOA with up to 5 layers, each depth started from
the one below, in two ways: interpolated angles (Zhou et al. [30]) and one layer
of zeros added, so that more depth never gives a worse energy. Medians over 10
seeds (one LABS instance per size, market split only at 10). The first table is the
chance of measuring an optimal answer with 5 layers:

| Family | 8 | 10 | 12 | 14 | 16 qubits |
| --- | ---: | ---: | ---: | ---: | ---: |
| maxcut_regular | 0.8189 | 0.6186 | 0.3528 | 0.3221 | 0.2373 |
| random_ksat | 0.4798 | 0.3881 | 0.3274 | 0.1001 | 0.1718 |
| sherrington_kirkpatrick | 0.4342 | 0.3070 | 0.2448 | 0.1936 | 0.1639 |
| maximum_independent_set | 0.3955 | 0.3862 | 0.1983 | 0.1980 | 0.1460 |
| labs | 0.3851 | 0.2814 | 0.0178 | 0.0165 | 0.0003 |
| wishart | 0.0622 | 0.0168 | 0.0083 | 0.0028 | 0.0008 |
| xorsat_3regular | 0.0895 | 0.0504 | 0.0280 | 0.0155 | 0.0089 |
| number_partitioning | 0.0278 | 0.0075 | 0.0020 | 0.0005 | 0.0001 |
| market_split | | 0.0058 | | | |
| portfolio | 0.0163 | 0.0042 | 0.0011 | 0.0003 | 0.0001 |

And at 12 qubits, by number of layers: the chance of an optimal answer, and the
**approximation ratio** of the average answer (1 is the best cost, 0 the worst).

| Family | 1 | 3 | 5 layers | ratio, 5 layers |
| --- | ---: | ---: | ---: | ---: |
| maxcut_regular | 0.0281 | 0.1854 | 0.3528 | 0.935 |
| random_ksat | 0.0274 | 0.1610 | 0.3274 | 0.925 |
| sherrington_kirkpatrick | 0.0186 | 0.1174 | 0.2448 | 0.922 |
| maximum_independent_set | 0.0089 | 0.0614 | 0.1983 | 0.968 |
| xorsat_3regular | 0.0074 | 0.0191 | 0.0280 | 0.853 |
| labs | 0.0036 | 0.0015 | 0.0178 | 0.903 |
| wishart | 0.0021 | 0.0053 | 0.0083 | 0.972 |
| number_partitioning | 0.0011 | 0.0017 | 0.0020 | 0.993 |
| portfolio | 0.0006 | 0.0011 | 0.0011 | 0.998 |

- **Do not judge by the approximation ratio alone.** Number partitioning and
  portfolio reach 0.99 while the optimum is measured about once in 500 to 1000
  runs: a few very bad answers stretch the scale.
- More layers help a great deal on MaxCut, k-SAT, spin glasses and independent
  sets, and little on portfolio and partitioning.
- The optimizer finds local optima, so these are not the best values QAOA can
  reach at a depth. The energy never gets worse with depth, but the chance of an
  optimal answer can: it is not what the optimizer minimizes (LABS above).
- One LABS instance per size and 10 seeds elsewhere are too few to read a trend
  from single entries.

## Do the measures predict QAOA?

A generator that keeps the hardest of many instances is only as good as its
score. For each family and size, `tools/qaoa_hardness.py predict` ranks the 10
instances above by a measure and by how rarely QAOA with 5 layers finds an
optimum. The **rank correlation** (Spearman) is 1 if both orders agree and 0 if
they are unrelated. "Top is hard" is how often the instance scored hardest is in
the harder half for QAOA; guessing gives about 0.5.

| Measure | Mean rank correlation | Top is hard | Groups |
| --- | ---: | ---: | ---: |
| `random_probability` (fewer optimal answers) | 0.68 | 0.87 | 20 |
| `annealing_gap` (smaller) | 0.36 | 0.64 | 33 |
| `simulated_annealing` (more sweeps) | 0.35 | 0.74 | 40 |
| `descent_probability`, `tts99` | 0.31 | 0.77 | 41 |
| `gap` (smaller) | 0.18 | 0.54 | 32 |
| `local_minima` (more) | 0.07 | 0.57 | 36 |

A group is left out where all its instances have the same value, so the rows do
not cover the same groups. By family, averaged over sizes:

| Family | `annealing_gap` | `tts99` | `simulated_annealing` | `random_probability` |
| --- | ---: | ---: | ---: | ---: |
| random_ksat | 0.86 | 0.81 | 0.86 | 0.80 |
| sherrington_kirkpatrick | 0.79 | 0.55 | 0.55 | |
| maximum_independent_set | 0.54 | 0.65 | 0.79 | 0.83 |
| maxcut_regular | 0.51 | 0.42 | 0.59 | 0.41 |
| market_split | 0.37 | 0.29 | -0.07 | |
| number_partitioning | 0.24 | 0.06 | 0.11 | 0.68 |
| wishart | 0.15 | -0.24 | -0.28 | |
| portfolio | 0.06 | 0.06 | -0.17 | |
| xorsat_3regular | -0.28 | 0.14 | 0.49 | |

- The best predictor is the simplest: how few of the answers are optimal. It
  says nothing where every instance has the same number (spin glasses with
  Gaussian couplings, planted families with one solution).
- Gap, `tts99` and simulated annealing are useful on k-SAT, spin glasses,
  independent sets and MaxCut. Simulated annealing is the only one that works on
  XORSAT. **None** works on Wishart or portfolio, and only counting optimal
  answers on partitioning: there "the hardest of many" is close to a random
  choice.
- This is QAOA up to 5 layers and 16 qubits without noise, with 10 instances per
  group. One group's correlation is very uncertain; the family means are only
  indications.

## A classical baseline

`qcml.hardness.simulated_annealing` is the yardstick a quantum method should be
held to: random single-bit changes, accepted more rarely as a "temperature"
falls. The table gives the **sweeps** (tries of every bit once) needed to see an
optimum with 99% probability, medians over 20 seeds (one LABS instance), from
`tools/qaoa_hardness.py classical`:

| Family | 8 | 10 | 12 | 14 | 16 | 18 | 20 qubits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| maxcut_regular | 20 | 20 | 37 | 43 | 87 | 50 | 91 |
| random_ksat | 20 | 27 | 31 | 57 | 54 | 48 | 99 |
| maximum_independent_set | 20 | 24 | 41 | 42 | 64 | 99 | 102 |
| sherrington_kirkpatrick | 35 | 69 | 113 | 84 | 117 | 159 | 252 |
| labs | 20 | 20 | 156 | 84 | 399 | 1288 | 18375 |
| xorsat_3regular | 165 | 302 | 547 | 933 | 1476 | 2200 | 3638 |
| wishart | 114 | 362 | 893 | 2443 | 6786 | 22980 | 92057 |
| number_partitioning | 133 | 402 | 1502 | 4801 | 13112 | 69031 | 92057 |
| portfolio | 189 | 545 | 1935 | 7039 | 30655 | 92057 | none |

- 20 is the floor: one run of 20 sweeps almost always succeeds. 92057 means one
  success in 1000 runs, and "none" no success: read these as "at least this much".
- MaxCut, k-SAT and independent sets are **easy** for it at these sizes. A
  quantum method that does well only there has not been shown to do anything hard.
- Partitioning, Wishart and portfolio get hard fastest. For portfolio that owes
  much to the penalty that holds the budget: annealing by single flips must pass
  through answers that break it.
- The schedule and the 20 sweeps were not tuned per family, so another solver, or
  another schedule, can do much better. XORSAT is solved by linear algebra.

## Larger sizes and noise

Optimizing QAOA on every instance gets slow beyond 16 qubits. Here the angles of
5 layers were optimized on three other instances with 12 qubits and then reused
unchanged (own design; `tools/qaoa_hardness.py transfer`). Medians over 5 seeds:
the chance of an optimal answer without noise.

| Family | 8 | 12 | 16 | 20 qubits |
| --- | ---: | ---: | ---: | ---: |
| maxcut_regular | 0.7286 | 0.4174 | 0.2029 | 0.1963 |
| maximum_independent_set | 0.4442 | 0.2773 | 0.0783 | 0.0465 |
| random_ksat | 0.3978 | 0.2644 | 0.1082 | 0.1115 |
| sherrington_kirkpatrick | 0.2253 | 0.1746 | 0.0711 | 0.0489 |
| xorsat_3regular | 0.0942 | 0.0292 | 0.0093 | 0.0029 |
| wishart | 0.0572 | 0.0071 | 0.0006 | 0.0001 |
| labs | 0.0796 | 0.0106 | 0.0004 | < 0.00005 |
| number_partitioning | 0.0242 | 0.0019 | 0.0001 | < 0.00005 |
| portfolio | 0.0145 | 0.0011 | 0.0001 | < 0.00005 |

And with simulated noise at 10 qubits: an error after 0.1% of one-qubit gates and
1% of two-qubit gates, and 1% wrong readings.

| Family | no noise | noise |
| --- | ---: | ---: |
| maxcut_regular | 0.7470 | 0.2802 |
| maximum_independent_set | 0.3957 | 0.1303 |
| xorsat_3regular | 0.0520 | 0.0186 |
| labs | 0.0456 | 0.0391 |
| sherrington_kirkpatrick | 0.1865 | 0.0212 |
| random_ksat | 0.3308 | 0.0130 |
| wishart | 0.0197 | 0.0044 |
| number_partitioning | 0.0066 | 0.0028 |
| portfolio | 0.0041 | 0.0014 |

- Reused angles are not the best angles of each instance, so these are lower
  values than the tables above can reach.
- Noise costs most where the circuit has many gates, such as dense couplings.
- Nothing here ran on a real quantum computer.

## References

How far each source was checked: **read** means the relevant sections,
**checked** the statement cited here was found in the paper, not the whole proof, **listed** only its title, authors and venue were
checked (in Crossref); what this page says about a listed source is common
knowledge of the field, not verified against its text.

1. Garey, Johnson, Stockmeyer, *Some simplified NP-complete graph problems*, 1976. [doi](https://doi.org/10.1016/0304-3975(76)90059-1) (listed)
2. Barahona, *On the computational complexity of Ising spin glass models*, 1982. [doi](https://doi.org/10.1088/0305-4470/15/10/028) (listed)
3. Håstad, *Some optimal inapproximability results*, 2001. [doi](https://doi.org/10.1145/502090.502098) (listed)
4. Goemans, Williamson, *Improved approximation algorithms for maximum cut and satisfiability problems using semidefinite programming*, 1995. [doi](https://doi.org/10.1145/227683.227684) (listed)
5. Khot, Kindler, Mossel, O'Donnell, *Optimal inapproximability results for MAX-CUT and other 2-variable CSPs?*, 2007. [doi](https://doi.org/10.1137/S0097539705447372) (listed)
6. Gamarnik, *The overlap gap property: a geometric barrier to optimizing over random structures*. [arXiv:2109.14409v1](https://arxiv.org/abs/2109.14409v1) (read)
7. Coja-Oghlan, Efthymiou, *On independent sets in random graphs*. [arXiv:1007.1378v3](https://arxiv.org/abs/1007.1378v3) (checked)
8. Gamarnik, Sudan, *Limits of local algorithms over sparse random graphs*. [arXiv:1304.1831v1](https://arxiv.org/abs/1304.1831v1) (checked)
9. Gamarnik, Kızıldağ, *Algorithmic obstructions in the random number partitioning problem*. [arXiv:2103.01369v1](https://arxiv.org/abs/2103.01369v1) (checked)
10. Barak et al., *A nearly tight sum-of-squares lower bound for the planted clique problem*. [arXiv:1604.03084v2](https://arxiv.org/abs/1604.03084v2) (checked)
11. Ding, Sly, Sun, *Proof of the satisfiability conjecture for large k*. [arXiv:1411.0650v3](https://arxiv.org/abs/1411.0650v3) (checked)
12. Mertens, *Phase transition in the number partitioning problem*. [arXiv:cond-mat/9807077v3](https://arxiv.org/abs/cond-mat/9807077v3) (read)
13. Borgs, Chayes, Pittel, *Phase transition and finite-size scaling for the integer partitioning problem*, 2001. [doi](https://doi.org/10.1002/rsa.10004) (listed)
14. Farhi, Goldstone, Gutmann, *A quantum approximate optimization algorithm*. [arXiv:1411.4028v1](https://arxiv.org/abs/1411.4028v1) (checked)
15. Wurtz, Love, *MaxCut QAOA performance guarantees for p > 1*. [arXiv:2010.11209v2](https://arxiv.org/abs/2010.11209v2) (checked)
16. Farhi, Gamarnik, Gutmann, *The QAOA needs to see the whole graph: a typical case*. [arXiv:2004.09002v1](https://arxiv.org/abs/2004.09002v1) (checked)
17. Farhi, Gamarnik, Gutmann, *The QAOA needs to see the whole graph: worst case examples*. [arXiv:2005.08747v1](https://arxiv.org/abs/2005.08747v1) (checked)
18. Bravyi, Kliesch, Koenig, Tang, *Obstacles to state preparation and variational optimization from symmetry protection*. [arXiv:1910.08980v1](https://arxiv.org/abs/1910.08980v1) (checked)
19. Marwaha, *Local classical MAX-CUT algorithm outperforms p = 2 QAOA on high-girth regular graphs*. [arXiv:2101.05513v2](https://arxiv.org/abs/2101.05513v2) (checked)
20. Barak, Marwaha, *Classical algorithms and quantum limitations for maximum cut on high-girth graphs*. [arXiv:2106.05900v1](https://arxiv.org/abs/2106.05900v1) (checked)
21. Basso, Gamarnik, Mei, Zhou, *Performance and limitations of the QAOA at constant levels on large sparse hypergraphs and spin glass models*. [arXiv:2204.10306v2](https://arxiv.org/abs/2204.10306v2) (checked)
22. Chou, Love, Sandhu, Shi, *Limitations of local quantum algorithms on random MAX-k-XOR and beyond*. [arXiv:2108.06049v3](https://arxiv.org/abs/2108.06049v3) (checked)
23. Akshay et al., *Reachability deficits in quantum approximate optimization*. [arXiv:1906.11259v2](https://arxiv.org/abs/1906.11259v2) (checked)
24. Koch et al., *Quantum Optimization Benchmarking Library: the intractable decathlon*. [arXiv:2504.03832v2](https://arxiv.org/abs/2504.03832v2) (read)
25. Packebusch, Mertens, *Low autocorrelation binary sequences*. [arXiv:1512.02475v2](https://arxiv.org/abs/1512.02475v2) (read)
26. Shaydulin et al., *Evidence of scaling advantage for the QAOA on a classically intractable problem*. [arXiv:2308.02342v2](https://arxiv.org/abs/2308.02342v2) (checked)
27. Kowalsky, Albash, Hen, Lidar, *3-regular 3-XORSAT planted solutions benchmark of classical and quantum heuristic optimizers*. [arXiv:2103.08464v2](https://arxiv.org/abs/2103.08464v2) (read)
28. Hamze et al., *The Wishart planted ensemble*. [arXiv:1906.00275v2](https://arxiv.org/abs/1906.00275v2) (read)
29. Boulebnane, Montanaro, *Solving boolean satisfiability problems with the QAOA*. [arXiv:2208.06909v1](https://arxiv.org/abs/2208.06909v1) (read)
30. Zhou, Wang, Choi, Pichler, Lukin, *Quantum approximate optimization algorithm: performance, mechanism, and implementation on near-term devices*. [arXiv:1812.01041v2](https://arxiv.org/abs/1812.01041v2) (read)
31. Pisinger, *Where are the hard knapsack problems?*, 2005. [doi](https://doi.org/10.1016/j.cor.2004.03.002) (listed)
32. Jooken, Leyman, De Causmaecker, *A new class of hard problem instances for the 0-1 knapsack problem*, 2022. [doi](https://doi.org/10.1016/j.ejor.2021.12.009) (listed; the same authors summarize it in [arXiv:2211.09665v1](https://arxiv.org/abs/2211.09665v1), read)
33. Smith-Miles, Christiansen, Muñoz, *Revisiting "Where are the hard knapsack problems?" via instance space analysis*, 2021. [doi](https://doi.org/10.1016/j.cor.2020.105184) (listed)
34. Hen et al., *Probing for quantum speedup in spin glass problems with planted solutions*. [arXiv:1502.01663v3](https://arxiv.org/abs/1502.01663v3) (checked)
35. Perera et al., *Chook: a comprehensive suite for generating binary optimization problems with planted solutions*. [arXiv:2005.14344v2](https://arxiv.org/abs/2005.14344v2) (read)
36. Montanari, *Optimization of the Sherrington-Kirkpatrick Hamiltonian*. [arXiv:1812.10897v2](https://arxiv.org/abs/1812.10897v2) (checked)
37. Farhi, Goldstone, Gutmann, Zhou, *The QAOA and the Sherrington-Kirkpatrick model at infinite size*. [arXiv:1910.08187v4](https://arxiv.org/abs/1910.08187v4) (read)
38. Dembo, Montanari, Sen, *Extremal cuts of sparse random graphs*. [arXiv:1503.03923v2](https://arxiv.org/abs/1503.03923v2) (checked)
39. Smith-Miles, Lopes, *Measuring instance difficulty for combinatorial optimization problems*, 2012. [doi](https://doi.org/10.1016/j.cor.2011.07.006) (listed)
40. Lucas, *Ising formulations of many NP problems*. [arXiv:1302.5843v3](https://arxiv.org/abs/1302.5843v3) (checked)
41. Dunning, Gupta, Silberholz, *What works best when? A systematic evaluation of heuristics for Max-Cut and QUBO*, 2018. [doi](https://doi.org/10.1287/ijoc.2017.0798) (listed)
