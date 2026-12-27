#!/usr/bin/env bash
set -eu
poetry check --lock
poetry run ruff check --config pyproject.toml api src tests
for script in scripts/*.sh .githooks/pre-commit; do
    bash -n "$script"
done
poetry run pytest -q "$@"
