# Releasing qcml

Releases are made by pushing a version tag. The workflow
`.github/workflows/release.yml` then compiles the package for Linux, macOS and
Windows and publishes the files to PyPI.
Only a maintainer does these steps.

## Before the tag

1. Merge everything for the release into `main`. CI must be green (lint, tests on
   Python 3.11–3.13, PyTorch backend, model tests, docs, build).
2. Check that the version is the same in `pyproject.toml` and `CITATION.cff`
   (the release workflow stops if the tag and `pyproject.toml` differ).
3. In `CHANGELOG.md`, replace `unreleased` in the heading of the version with the
   date (`## [0.2.0] - 2026-MM-DD`), and keep an empty `## [Unreleased]` above it.
   Update `date-released` in `CITATION.cff`.
4. Run the full checks on a clean checkout:

   ```bash
   ruff check . && ruff format --check .
   pytest                       # about 5 minutes
   make doctest
   mkdocs build --strict
   uv build && uvx twine check --strict dist/*
   ```

5. Try the wheel in a new environment, away from the repository:

   ```bash
   uv venv /tmp/check && VIRTUAL_ENV=/tmp/check uv pip install dist/*.whl
   cd /tmp && /tmp/check/bin/python -I -c "import qcml; print(qcml.__version__)"
   /tmp/check/bin/qcml-benchmark --models SVC --datasets linearly_separable --seeds 2
   ```

## Make the release

```bash
git tag v0.2.0
git push origin v0.2.0
```

Or on the GitHub website: Releases → Draft a new release → "Choose a tag" → type
`v0.2.0` and pick "Create new tag on publish" → target `main` → Publish release.

Then check the "Release" workflow on GitHub and the new page on
<https://pypi.org/project/qcml/>. The workflow also creates the GitHub release; edit it
and paste the CHANGELOG section as its text. A Zenodo record is created from the GitHub
release if the repository is switched on at <https://zenodo.org/account/settings/github/>.

## One-time setup

- PyPI trusted publishing: pypi.org → qcml → Publishing → add a GitHub publisher
  (owner `albertnieto`, repository `qcml`, workflow `release.yml`, environment `pypi`).
- GitHub Pages for the docs: Settings → Pages → Source: "GitHub Actions". The docs
  workflow publishes on version tags and can be started by hand (Actions → Docs →
  Run workflow).
- Let tags publish the docs: Settings → Environments → `github-pages` → Deployment
  branches and tags → add a tag rule `v*`. Without it GitHub only allows `main`, and
  the docs run started by a tag fails.
