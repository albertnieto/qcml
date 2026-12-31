# make            build main.pdf from the stored result files
# make results    run every measurement again (needs requirements.txt; several hours)
PYTHON ?= python
RUNS ?= /tmp/qcml-paper-runs

main.pdf: main.tex supplement.tex references.bib generated/numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

generated/numbers.tex: make_tables.py make_figures.py $(wildcard data/*)
	$(PYTHON) make_tables.py
	$(PYTHON) make_figures.py

results:
	$(PYTHON) -W ignore experiments/agreement.py data
	$(PYTHON) -W ignore experiments/backends.py data
	$(PYTHON) -W ignore experiments/timing.py data
	OMP_NUM_THREADS=1 $(PYTHON) -W ignore experiments/study.py data --runs $(RUNS)
	OMP_NUM_THREADS=1 $(PYTHON) -W ignore experiments/networks.py data --runs $(RUNS)
	OMP_NUM_THREADS=1 $(PYTHON) -W ignore experiments/noise.py data
	OMP_NUM_THREADS=1 $(PYTHON) -W ignore experiments/scaling.py data --runs $(RUNS)

clean:
	latexmk -C main.tex
	rm -rf generated

.PHONY: results clean
