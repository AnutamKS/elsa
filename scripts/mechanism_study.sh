#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/pilot_ifm.yaml}"
source_root="${2:-runs/pilot_ifm}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
for arm in elsa_recovery adapter_shared adapter_loop lqr_controller_only lqr_fixed_mask actadd_shared actadd_loop; do
    printf '\n=== %s ===\n' "$arm"
    "$python_bin" -m looped.study --config "$config" --source-root "$source_root" --arm "$arm"
done
