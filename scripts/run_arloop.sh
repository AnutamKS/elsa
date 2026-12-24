#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv-ouro/bin/python}"
case "${1:-help}" in
  download)
    "$python_bin" - <<'PY'
from pathlib import Path
import subprocess
from looped.adapters.arloop import REVISION,WEIGHT_DIGESTS,SOURCE_DIGESTS
from looped.adapters.ouro import digest
root=Path('artifacts/arloop');root.mkdir(parents=True,exist_ok=True)
for name,expected in {**SOURCE_DIGESTS,**WEIGHT_DIGESTS}.items():
    path=root/name
    if path.exists() and digest(path)==expected:continue
    temp=root/(name+'.download')
    subprocess.run(['curl','-fL','--retry','2','-C','-',f'https://huggingface.co/osunlp/ARLoop-0.6B/resolve/{REVISION}/{name}','-o',str(temp)],check=True)
    if digest(temp)!=expected:raise RuntimeError(f'Checksum mismatch: {name}')
    temp.replace(path)
PY
    ;;
  dense-smoke) exec "$python_bin" -m looped.arloop_smoke ;;
  smoke)
    for arm in dense pgd_shared_init pgd_unshared_init pgd_plant pgd_dense pgd_sparse_consistent; do
      "$python_bin" -m looped.ouro_train --config configs/smoke_arloop.yaml --arm "$arm"
    done ;;
  followup)
    shift
    "$python_bin" -m looped.arloop_followup "$@"
    exec "$python_bin" -m looped.arloop_report "$@" ;;
  pilot)
    for arm in dense pgd_shared_init pgd_unshared_init pgd_plant pgd_dense pgd_fixed_loop pgd_adapter_shared pgd_projected_k pgd_sparse_h pgd_sparse_consistent; do
      "$python_bin" -m looped.ouro_train --config configs/pilot_arloop.yaml --arm "$arm"
    done ;;
  *) printf 'Usage: %s {download|dense-smoke|smoke|pilot|followup [--sequences N]}\n' "$0" ;;
esac
