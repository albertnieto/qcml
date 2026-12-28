# The qcml paper

LaTeX source of the paper that describes qcml, and everything needed to repeat its numbers.

| Path | What it is |
| --- | --- |
| `main.tex`, `references.bib` | the text |
| `experiments/agreement.py` | qcml against independent references |
| `experiments/backends.py` | the same circuits on all five simulator backends |
| `experiments/timing.py` | time for a kernel matrix in several libraries |
| `experiments/study.py` | quantum kernels against classical models |
| `experiments/networks.py` | trained quantum circuits against classical models |
| `experiments/noise.py` | quantum kernels with limited shots and with noise |
| `experiments/hardware.py` | kernel matrices on a real quantum computer (IBM account needed) or an imitation |
| `data/` | small result tables; each `.meta.json` has the date, the commit, the processor and the versions |
| `make_tables.py` | turns `data/` into LaTeX tables and numbers |
| `make_figures.py` | draws the figures from `data/` |

```bash
make            # build main.pdf from the stored results (needs latexmk)
make results    # measure everything again (needs requirements.txt, several hours)
```

Close other programs before `timing.py`: it runs on one core and is easily disturbed.

`study.py` and `networks.py` continue where they stopped if you give the same `--runs`
folder. `hardware.py` is not part of `make results`, because it uses paid or limited
machine time. Try it first with `--chip fake`.
