#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ $# -eq 0 ]]; then set -- 42 43 44; fi
for seed in "$@"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo 'Pass individual seeds, e.g. 42 43 44' >&2; exit 1; }
    root="runs/replicates/seed-$seed"
    mkdir -p "$root"
    config="$root/config.yaml"
    "$python_bin" - "$seed" "$config" "$root" <<'PY'
import sys,yaml
from pathlib import Path
seed, config, root=sys.argv[1:]
c=yaml.safe_load(Path('configs/pilot_ifm.yaml').read_text());c.update(seed=int(seed),output_dir=root+'/pilot')
Path(config).write_text(yaml.safe_dump(c,sort_keys=False))
PY
    for variant in elsa_shared elsa_unshared lqr_loop lqr_loop_fixed; do
        "$python_bin" -m looped.fit_ifm --config "$config" --variant "$variant"
    done
    for arm in elsa_recovery adapter_loop lqr_controller_only lqr_fixed_mask; do
        "$python_bin" -m looped.study --config "$config" --arm "$arm" --source-root "$root/pilot" --output-root "$root/mechanism"
    done
done
