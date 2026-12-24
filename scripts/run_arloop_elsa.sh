#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv-ouro/bin/python}"
"$python_bin" -m looped.ouro_train --config configs/smoke_arloop_elsa.yaml --arm elsa_shared
for arm in elsa_shared elsa_recovery adapter_shared lqr_projected_k lqr_joint
do
    "$python_bin" -m looped.ouro_train --config configs/pilot_arloop_elsa.yaml --arm "$arm"
done
