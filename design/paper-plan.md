# Library paper: work plan

**Goal:** an arXiv-ready paper about qcml whose every number comes from a script.
**Spec:** [paper.md](paper.md). Done in one session, task by task, on branch
`claude/lucid-bohr-pokuoq`.

## Global constraints

- Only `paper/` and `design/paper*.md` change. Bugs found in qcml go to the owner agent.
- Every script takes an output folder and records library versions, seeds and date.
- Every timing also checks that the results match.
- No number is typed by hand in the text: `make_tables.py` writes LaTeX tables and macros.
- Numbers made before 0.3 are marked DRAFT in the PDF.
- Every reference is looked up (arXiv, DOI) before it goes into `references.bib`.

## Tasks

- [ ] 1. `experiments/agreement.py` (M1): one row per check: `area, name, reference,
      n_values, max_abs_diff`. Fails (exit 1) when a difference is above its stated
      tolerance.
- [ ] 2. `experiments/backends.py` (M2): random circuits, algorithms and an OpenQASM 3
      round trip on PennyLane and Qiskit; same columns.
- [ ] 3. `experiments/timing.py` (M3): kernel matrix time for qcml, sQUlearn, Qiskit ML
      and plain PennyLane; same circuit; median of repeats; largest difference from qcml.
- [ ] 4. `experiments/study.py` (M4): the benchmark, resumable; summary and tests.
- [ ] 5. `make_tables.py` and `Makefile`: one command from result files to PDF.
- [ ] 6. `main.tex` and `references.bib`: text, comparison table with sources.
- [ ] 7. Review: every claim against its evidence, references, overfull lines, pages.
- [ ] 8. After 0.3 is released: rerun 1 to 4 on the release, remove DRAFT.

## What could go wrong

- Two libraries use different angle or qubit-order rules: compare matrices, not names.
- A timing measures a cache or the first compile: time new data, report first call apart.
- A model fails on some seeds: the table reports the number of failed runs.
- A reference library is missing: the script says so instead of skipping quietly.
- Test data leaks through scaling or PCA: both are fitted inside each training fold.
