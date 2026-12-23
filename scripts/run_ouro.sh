#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv-ouro/bin/python}"
mode="${1:-help}"
case "$mode" in
  dense-smoke) exec "$python_bin" -m looped.ouro_smoke --device auto --backward ;;
  smoke)
    for arm in dense elsa_shared elsa_unshared lqr_loop lqr_loop_fixed adapter_shared pgd_plant pgd_dense pgd_sparse_consistent; do
      "$python_bin" -m looped.ouro_train --config configs/smoke_ouro.yaml --arm "$arm"
    done ;;
  pilot)
    for arm in dense elsa_shared elsa_unshared elsa_recovery lqr_loop_fixed lqr_loop lqr_all adapter_shared pgd_plant pgd_dense pgd_projected_k pgd_sparse_h pgd_sparse_consistent; do
      "$python_bin" -m looped.ouro_train --config configs/pilot_ouro.yaml --arm "$arm"
    done ;;
  full-pgd-smoke)
    for arm in dense pgd_shared_init pgd_plant pgd_dense pgd_sparse_consistent; do
      "$python_bin" -m looped.ouro_train --config configs/smoke_ouro_full_pgd.yaml --arm "$arm"
    done ;;
  full-pgd)
    for arm in dense pgd_shared_init pgd_plant pgd_dense pgd_projected_k pgd_sparse_h pgd_sparse_consistent pgd_adapter_shared pgd_fixed_loop; do
      "$python_bin" -m looped.ouro_train --config configs/pilot_ouro_full_pgd.yaml --arm "$arm"
    done ;;
  full-pgd-sweep)
    for spec in rank4 rank16 ctrl0005 ctrl002 plant0001 plant001; do
      config="runs/ouro_full_pgd_sweep/$spec/config.yaml"
      mkdir -p "$(dirname "$config")"
      "$python_bin" - "$spec" "$config" <<'PYTHON'
import sys,yaml
from pathlib import Path
spec,path=sys.argv[1:]
c=yaml.safe_load(Path('configs/pilot_ouro_full_pgd.yaml').read_text())
if spec.startswith('rank'):c['rank']=int(spec[4:])
elif spec.startswith('ctrl'):c['controller_lr']={'ctrl0005':.0005,'ctrl002':.002}[spec]
else:c['pgd_lr']={'plant0001':.0001,'plant001':.001}[spec]
c['study_output_root']=f'runs/ouro_full_pgd_sweep/{spec}/study'
Path(path).write_text(yaml.safe_dump(c,sort_keys=False))
PYTHON
      if [[ "$spec" == plant* ]]; then "$python_bin" -m looped.ouro_train --config "$config" --arm pgd_plant; fi
      "$python_bin" -m looped.ouro_train --config "$config" --arm pgd_dense
    done ;;
  sweep)
    # Same established ELSA checkpoint, change one control hyperparameter at a time.
    for spec in rank4 rank16 lr0005 lr002; do
      config="runs/ouro_sweep/$spec/config.yaml"
      mkdir -p "$(dirname "$config")"
      "$python_bin" - "$spec" "$config" <<'PYTHON'
import sys,yaml
from pathlib import Path
spec,path=sys.argv[1:]
c=yaml.safe_load(Path('configs/pilot_ouro.yaml').read_text())
if spec.startswith('rank'):c['rank']=int(spec[4:])
else:c['controller_lr']={'lr0005':.0005,'lr002':.002}[spec]
c['study_output_root']=f'runs/ouro_sweep/{spec}/study'
Path(path).write_text(yaml.safe_dump(c,sort_keys=False))
PYTHON
      "$python_bin" -m looped.ouro_train --config "$config" --arm lqr_joint
    done ;;
  arm)
    shift; [[ $# -ge 1 ]] || { echo 'Specify the arm name'; exit 2; }
    arm="$1"; shift
    exec "$python_bin" -m looped.ouro_train --config "${1:-configs/pilot_ouro.yaml}" --arm "$arm" ;;
  help|--help|-h)
    printf 'Usage: %s {dense-smoke|smoke|pilot|full-pgd-smoke|full-pgd|full-pgd-sweep|sweep|arm NAME [CONFIG]}\n' "$0"
    printf 'Pilot uses matched selected physical matrices; full-core ADMM is gated by the memory estimate.\n' ;;
  *) echo 'Unknown action'; exit 2 ;;
esac
