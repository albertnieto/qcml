# Library paper: design

Status: **approved by the user.** Sole author: Albert Nieto Morales. The work plan is in
`design/paper-plan.md`.

## Why

Users should be able to cite a paper about qcml, not only the Zenodo archive.
The paper is for researchers who use qcml or are choosing a library.

- **Goal:** a paper on arXiv that describes qcml, shows that its numbers are right,
  and becomes the preferred citation.
- **Not a goal:** claiming a quantum advantage, a new method, or the fastest simulator.
- **It fails if** it reads as a list of features, if a number cannot be repeated, or
  if it contains a claim or reference nobody checked.

## Approaches

| Way | For | Against |
| --- | --- | --- |
| **Full library paper on arXiv (chosen direction)** | Citable, room for design and checks | More to write |
| Short paper in JOSS (a reviewed journal for software) | Peer reviewed | Little room; its current rules are not checked (site blocked here) |
| Study of benchmark mistakes, using qcml | New science | Not what the user wants; possible later paper |

The user asked for a library paper with arXiv as the minimum. JOSS can follow; read its
rules on earlier and overlapping papers first.

## Message

Working title: *qcml: a Python library for quantum computational methods and fair
comparison with classical machine learning*. The full words matter because "QCML" is
also used for Quantum Cognition Machine Learning (for example arXiv:2409.12805).

Three claims, each with evidence in the paper:

1. **One place for both sides.** Quantum and classical models and kernels share one
   scikit-learn interface, the same tuning rules and the same statistical tests.
2. **Circuits do not depend on one framework.** The same circuit runs on PennyLane and
   Qiskit, and is read and written as OpenQASM 3.
3. **The numbers are checked** against exact answers, paper formulas and other libraries.

## Sections

1. Introduction: the need, and what qcml is for
2. Related software, with a comparison table
3. Design: circuits, backends, algorithms, kernels and models, benchmark engine
4. What is included (one table, with the source paper of each method)
5. How correctness is checked
6. Examples: (a) quantum and classical kernels compared end to end;
   (b) one circuit on two backends
7. Measurements (below)
8. Limitations, how AI tools were used in development, availability, how to cite

## Compare with

- Machine learning: sQUlearn (2311.08990), Qiskit Machine Learning (2505.17756),
  TensorFlow Quantum (2003.02989), Qiboml (2510.11773), and Xanadu's qml-benchmarks
  (2403.07059), from which most qcml quantum models are adapted. Say so clearly.
- General: PennyLane (1811.04968), Qiskit (2405.08810), OpenQARP (2609.15697, the
  closest in scope; its algorithm list overlaps ours, its paper has no machine learning).

Every cell of the comparison table is checked in that library's current documentation or
code, with version and date. Rows where others are better stay in.

## Measurements

| # | What | Evidence for |
| --- | --- | --- |
| M1 | Largest difference between qcml and an independent reference, per kernel and algorithm | claim 3 |
| M2 | Same circuits on PennyLane and Qiskit: difference in results | claim 2 |
| M3 | Time to build kernel matrices, against sQUlearn, Qiskit ML and plain PennyLane, for several sizes; each timing also checks that the results match | honest cost |
| M4 | A benchmark: tuned quantum kernels against RBF, Matern, random forest, gradient boosting and logistic regression, on synthetic and real data, 20 seeds, with feature scaling tuned for every model | claim 1 |

M4 shows what the tool does. A tie or a loss for quantum models is a fine result.
Slow results in M3 are reported too.

## What qcml needs first

- The 0.3 release. The paper describes one released version, with its own Zenodo DOI.
- A `paper/` folder: LaTeX text, one script per measurement, small result tables, and one
  command that rebuilds every table and figure. Large outputs are not committed.
- Results in the paper use only public software, so realsv is mentioned only as planned.
- After arXiv accepts: put the paper in `CITATION.cff` (`preferred-citation`), the README
  and the docs. Keep the Zenodo DOI for exact versions.

No new algorithm is needed for the paper.

## Working with the other agents

- This work owns `paper/` and this file. It does not edit `qcml/algorithms`,
  `qcml/circuits`, `qcml/backends` or `qcml/optim.py`; bugs found go to their owner.
- Text, comparison table and scripts can start now. Final numbers are run once, on the
  released 0.3.

## Only the user can do

- Decide the authors and their affiliations. People are authors; AI tools are not.
- Read and check every sentence and reference, then submit from their own arXiv account
  (category quant-ph, cross-listed to cs.LG and cs.MS).
- Confirm on arXiv whether an endorsement is needed.

## Left to the builder

LaTeX class, figure style, exact sizes in M3 and datasets in M4 (fixed in writing before
the final run).
