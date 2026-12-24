#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv-ouro/bin/python}"
case "${1:-pilot}" in
  smoke) config=configs/smoke_arloop_joint.yaml; sequences=2 ;;
  pilot) "$0" smoke; config=configs/pilot_arloop_joint.yaml; sequences=64 ;;
  *) echo 'Usage: ./scripts/run_arloop_joint.sh [smoke|pilot]' >&2; exit 2 ;;
esac
for arm in elsa_from_dense lqr_from_dense
do
    "$python_bin" -m looped.ouro_train --config "$config" --arm "$arm"
done
"$python_bin" -m looped.arloop_followup --config "$config" --sequences "$sequences"
