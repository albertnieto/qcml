# Contributing to qcml

Thank you for helping improve qcml! This guide explains how to set up the
project, the standards a change must meet, and how to open a pull request.
If something here is unclear, please open an issue — that is a useful
contribution too.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug** — open a [bug report](https://github.com/albertnieto/qcml/issues/new?template=bug_report.yml).
  Include the qcml, Python, JAX and PennyLane versions and a short script
  that shows the problem.
- **Suggest a feature** — open a [feature request](https://github.com/albertnieto/qcml/issues/new?template=feature_request.yml)
  before writing a large change, so we can agree on the design first.
- **Add a kernel, model or dataset**, improve documentation, or add tests.

## Development setup

You need Python 3.11 or newer and [git](https://git-scm.com/). We recommend
[uv](https://docs.astral.sh/uv/), a fast Python package manager.

```bash
# 1. Fork the repository on GitHub, then clone your fork
git clone https://github.com/<your-username>/qcml.git
cd qcml

# 2. Create a virtual environment and install qcml with the dev tools
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e . --group dev   # add ".[torch]" instead of "." for PyTorch

# After a change in rust/, compile it again
make native

# 3. Install the git hooks that format and lint your code on each commit
pre-commit install
```

The slowest loops are written in Rust, so installing from the repository needs
[Rust](https://rustup.rs) (`pip install qcml` does not).

Without uv: `python -m venv .venv`, activate it, then
`pip install -e . && pip install --group dev` (needs pip 25.1 or newer).

## Making a change

1. Create a branch: `git checkout -b fix-rbf-gamma`.
2. Make your change, with tests (see below).
3. Run the checks:

   ```bash
   make lint     # ruff check + ruff format --check
   make test     # fast tests, about 40 seconds
   make test-all # also trains every model; run it if you touched qcml/models
   ```

4. Add a line to `CHANGELOG.md` under **Unreleased**, in the right section
   (Added, Changed, Fixed, Removed), if users will notice the change.
5. Commit with a clear message in the imperative mood, for example
   `Fix default gamma of rbf_kernel`, and push to your fork.
6. Open a pull request against `main` and fill in the template.

## Standards

- **Correctness first.** qcml is used to publish benchmark results. If a
  change alters the value a kernel or model returns, say so in the pull
  request and in the changelog.
- **Tests.** Every bug fix needs a test that fails without the fix. New
  kernels need a test that compares their value to a reference (scikit-learn
  or a formula) on every backend. Mark tests that take more than a few
  seconds with `@pytest.mark.slow`. Tests must only write to `tmp_path`.
- **Files.** The root folder is closed, and data and results stay out of git. Read
  "Where files go" in `AGENTS.md`; `tools/check_layout.py` checks it in pre-commit and CI.
- **Style.** [Ruff](https://docs.astral.sh/ruff/) checks and formats the code;
  `pre-commit` runs it for you. Write Google-style docstrings (`Args:`,
  `Returns:`, `Raises:`).
- **scikit-learn API.** Models store their constructor arguments unchanged
  and put learned values in attributes ending with `_`, so that
  `sklearn.base.clone` works.
- **Optional dependencies.** Don't import optional packages (PyTorch,
  matplotlib, Qiskit, …) at the top of modules that core code imports.
- **License headers.** New files start with the Apache 2.0 header used in the
  rest of the package. Files adapted from
  [XanaduAI/qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks) keep
  their original copyright line.

More detail on the architecture and project rules is in [AGENTS.md](AGENTS.md).

## Review process

A maintainer will review your pull request, usually within a week. Small,
focused pull requests are reviewed faster than large ones. All CI checks must
pass before merging.

## Releases (maintainers)

1. Move the **Unreleased** entries in `CHANGELOG.md` under a new version
   heading and update `version` in `pyproject.toml` and `CITATION.cff`.
2. Merge to `main`, then tag and push: `git tag v0.2.0 && git push origin v0.2.0`.
3. The release workflow builds the package, publishes it to PyPI and creates
   the GitHub release.
