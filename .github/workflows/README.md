# GitHub Actions workflows

This is an internal repository, so only the checks needed for day-to-day development are kept here. Docs publishing, PyPI releases, nightly upstream-compatibility runs and lowest-dependency tests are intentionally left to the public repository.

## Static checks (`static_checks.yml`)

Runs `ruff check` (which also enforces the copyright header via `CPY001`), `ruff format --check`, `mypy`, `pylint`, doctests and `reno lint` on `qiskit_addon_opt_mapper` and `test`.

## Tests (`tests.yml`)

Runs the test suite with coverage on Python 3.10-3.13, checks per-file coverage of changed files on pull requests, and executes the how-to notebooks.
