#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/pilot_ifm.yaml}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    printf 'Python environment missing: %s\n' "$python_bin" >&2
    exit 1
fi
for variant in elsa_shared elsa_unshared lqr_loop lqr_all; do
    printf '\n=== %s ===\n' "$variant"
    "$python_bin" -m looped.fit_ifm --config "$config" --variant "$variant"
done
