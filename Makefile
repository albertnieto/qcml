# Common development tasks. Run `make help` to list them.
.DEFAULT_GOAL := help
PY ?= python

.PHONY: help install test test-all coverage lint format doctest build clean native

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Install qcml in editable mode with development tools
	uv pip install -e . --group dev
	pre-commit install

native: ## Compile the Rust part again after a change in rust/
	uv pip install -e . --no-deps

test: ## Run the fast test suite
	$(PY) -m pytest -m "not slow"

test-all: ## Run every test, including model smoke tests (slow)
	$(PY) -m pytest

coverage: ## Run tests with a coverage report
	$(PY) -m pytest -m "not slow" --cov=qcml --cov-report=term-missing

doctest: ## Run the examples in docstrings
	$(PY) -m pytest --doctest-modules qcml/kernels/classical/*_kernel.py qcml/kernels/quantum_kernels.py qcml/utils/circuits.py qcml/utils/kernel.py qcml/bench/grid_search.py qcml/bench/benchmark.py qcml/bench/experiment.py qcml/bench/conditions.py qcml/bench/cost.py qcml/bench/shards.py qcml/bench/report.py qcml/bench/statistics.py qcml/metrics.py qcml/kernels/custom.py qcml/kernels/analysis.py qcml/kernels/combine.py qcml/kernels/bandwidth.py qcml/kernels/approximation.py qcml/kernels/multiple.py qcml/kernels/qiskit_kernels.py qcml/models/classical/kernel_models.py qcml/data/two_curves.py qcml/data/hidden_manifold.py qcml/data/linearly_separable.py qcml/data/bars_and_stripes.py qcml/data/classical.py qcml/data/spins.py qcml/data/registry.py qcml/data/real.py qcml/data/regression.py qcml/data/quantum.py qcml/data/timeseries.py qcml/models/classical/svc.py qcml/models/generative.py qcml/models/quantum/kernel_regression.py qcml/models/quantum/regression.py qcml/circuits/ir.py qcml/circuits/recording.py qcml/circuits/openqasm.py qcml/backends/__init__.py qcml/backends/conformance.py qcml/backends/pennylane_device.py qcml/operators.py qcml/encoding.py qcml/problems.py qcml/optim.py qcml/algorithms/ansatz.py qcml/algorithms/vqe.py qcml/algorithms/qaoa.py qcml/algorithms/vqd.py qcml/algorithms/adapt.py qcml/algorithms/ssvqe.py qcml/algorithms/variational_time.py qcml/noise.py qcml/measurement.py qcml/shadows.py qcml/mitigation.py qcml/hardware/device.py qcml/tomography.py qcml/circuits/decompose.py qcml/circuits/simplify.py qcml/circuits/synthesis.py qcml/cutting.py qcml/trajectories.py qcml/leakage.py qcml/lindblad.py qcml/calibration.py qcml/noise_learning.py qcml/device_tests.py qcml/error_correction.py qcml/stabilizer.py qcml/mps.py qcml/pulse/schedule.py qcml/algorithms/time_evolution.py qcml/algorithms/phase_estimation.py qcml/algorithms/amplitude.py qcml/algorithms/block_encoding.py qcml/algorithms/qsvt.py qcml/algorithms/walks.py qcml/algorithms/born_machine.py qcml/algorithms/autoencoder.py qcml/algorithms/diagnostics.py qcml/algorithms/surrogate.py qcml/algorithms/reservoir.py qcml/algorithms/state_preparation.py qcml/algorithms/chemistry.py qcml/algorithms/integrals.py qcml/algorithms/spectrum.py qcml/algorithms/tapering.py qcml/algorithms/linear_systems.py qcml/algorithms/subspace.py qcml/algorithms/arithmetic.py qcml/algorithms/differential.py qcml/algorithms/shor.py qcml/algorithms/natural_gradient.py qcml/visualization/circuit_drawing.py

lint: ## Check code style
	ruff check .
	ruff format --check .
	$(PY) tools/check_layout.py

format: ## Fix code style
	ruff check --fix .
	ruff format .

build: clean ## Build wheel and sdist into dist/
	uv build
	uvx twine check --strict dist/*

clean: ## Remove build artefacts and caches
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .coverage htmlcov
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
