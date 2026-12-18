# Contributing

Contributions are welcome: bug reports, new models, kernels, datasets and
documentation.

- **Start here:** [CONTRIBUTING.md](https://github.com/albertnieto/qcml/blob/main/CONTRIBUTING.md)
  explains how to set up the project, run the tests and open a pull request.
- **Rules for correctness:** [AGENTS.md](https://github.com/albertnieto/qcml/blob/main/AGENTS.md)
  lists the rules every kernel and model must follow (valid kernels, the
  scikit-learn contract, seeds, optional dependencies). It is written for AI
  coding agents but applies to everyone.
- **Behaviour:** [Code of Conduct](https://github.com/albertnieto/qcml/blob/main/CODE_OF_CONDUCT.md).

## Quick setup

```bash
git clone https://github.com/albertnieto/qcml && cd qcml
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[torch]" --group dev
pytest -m "not slow"        # about 40 seconds
ruff check . && ruff format --check .
```

## Build these docs

```bash
uv pip install -e . --group docs
mkdocs serve                # http://127.0.0.1:8000
```

Every code example in the guides should run. The scripts in `examples/` are
run by the test suite; keep the guides in sync with them.
