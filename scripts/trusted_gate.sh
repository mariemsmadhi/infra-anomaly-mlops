#!/usr/bin/env bash
set -eu
args=()
if [[ ${BOOTSTRAP:-false} == true ]]; then args+=(--bootstrap); fi
poetry run python -m src.gate "$1" --version "$CANDIDATE_VERSION" \
    --run-id "$RUN_ID" --digest "$DIGEST" --report "reports/$1.json" "${args[@]}"
