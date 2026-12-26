# The qcml paper

LaTeX source of the paper that describes qcml, and everything needed to repeat its numbers.

| Path | What it is |
| --- | --- |
| `main.tex`, `references.bib` | the text |
| `experiments/agreement.py` | qcml against independent references |
| `experiments/backends.py` | the same circuits on PennyLane and Qiskit |
| `experiments/timing.py` | time for a kernel matrix in several libraries |
| `experiments/study.py` | quantum kernels against classical models |
| `data/` | small result tables; each `.meta.json` has the date and versions |
| `make_tables.py` | turns `data/` into LaTeX tables and numbers |

```bash
make            # build main.pdf from the stored results (needs latexmk)
make results    # measure everything again (needs requirements.txt, about 30 minutes)
```

Close other programs before `timing.py`: it runs on one core and is easily disturbed.
