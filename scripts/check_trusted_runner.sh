#!/usr/bin/env bash
set -euo pipefail

fail=0

check_command() {
    if command -v "$1" >/dev/null 2>&1; then
        printf 'PASS command: %s (%s)\n' "$1" "$(command -v "$1")"
    else
        printf 'FAIL command: %s is missing\n' "$1" >&2
        fail=1
    fi
}

check_command git
check_command poetry
check_command curl
check_command python3

if [[ -n "${MLFLOW_TRACKING_URI:-}" ]]; then
    printf 'PASS environment: MLFLOW_TRACKING_URI is set\n'
else
    printf 'FAIL environment: MLFLOW_TRACKING_URI is missing\n' >&2
    fail=1
fi

if [[ -n "${MLFLOW_TRACKING_TOKEN:-}" ]]; then
    printf 'PASS environment: MLFLOW_TRACKING_TOKEN is set\n'
else
    printf 'FAIL environment: MLFLOW_TRACKING_TOKEN is missing\n' >&2
    fail=1
fi

for name in PIPELINE_WORKSPACE SERVING_ROOT SERVING_API; do
    if [[ -n "${!name:-}" ]]; then
        printf 'PASS environment: %s is set\n' "$name"
    else
        printf 'INFO environment: %s is not set (set only on the promotion runner)\n' "$name"
    fi
done

if (( fail == 0)); then
    printf 'Trusted runner validation preflight passed.\n'
else
    printf 'Trusted runner validation preflight found blocking issues.\n' >&2
    exit 1
fi
