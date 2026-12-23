#!/usr/bin/env bash
# One entry point for the IFM mechanism studies. Training uses tqdm and saves JSONL.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
config="${STUDY_CONFIG:-configs/pilot_ifm.yaml}"
source_root="${STUDY_SOURCE:-runs/pilot_ifm}"
action="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi

usage() {
    cat <<'HELP'
Usage: ./scripts/run_studies.sh COMMAND [ARGS]

  priority           Matched ELSA, ActAdd, adapter and LQR recovery controls
  shared-to-unshared Initialize independent copies from the shared sparse checkpoint
  budget             Run both ELSA budget sweeps at 25, 50, 100, 200 steps
  adapters           Run priority controls and full output-basis adapter variants
  ablations          Run LQR component and cost ablations
  diagnostics        Generate mask, activation, subspace and linearity diagnostics
  verify             Reload checkpoints, confirm NLL and disable inference steering
  depth              Sweep evaluation recurrent depths
  pgd                Run matched 2:4 controller and plant PGD sweep
  sweeps             Run rank, calibration, and unstructured plant sparsity sweeps
  seeds [N ...]      Repeat key comparisons (default: 42 43 44)
  arm NAME [FLAGS]   Run a single study arm with optional looped.study arguments
  report             Refresh aggregate comparison and learning-curve figures
  all                Run the seven prepared phases sequentially
  help               Show this message

Completed runs with matching configurations are skipped. Incomplete arms restart.
STUDY_CONFIG, STUDY_SOURCE and PYTHON_BIN can override the default paths.

Examples:
  ./scripts/run_studies.sh shared-to-unshared
  ./scripts/run_studies.sh arm lqr_no_disturbance --steps 50
  ./scripts/run_studies.sh seeds 42 43 44
HELP
}

if [[ "$action" == "help" || "$action" == "--help" || "$action" == "-h" ]]; then
    usage
    exit 0
fi
if [[ ! -x "$python_bin" ]]; then
    printf 'Python environment missing: %s\n' "$python_bin" >&2
    exit 1
fi
phase() { ./scripts/remaining_matrix.sh "$1" "$config" "$source_root"; }
study() { "$python_bin" -m looped.study --config "$config" --source-root "$source_root" "$@"; }
case "$action" in
    priority) exec ./scripts/mechanism_study.sh "$config" "$source_root" ;;
    shared-to-unshared) study --arm shared_to_unshared "$@" ;;
    budget) phase 1 ;;
    adapters) phase 2 ;;
    ablations) phase 3 ;;
    diagnostics) phase 4 ;;
    verify) exec "$python_bin" -m looped.diagnostics verify --config "$config" --source-root "$source_root" --output runs/mechanism_diagnostics/verify "$@" ;;
    depth) exec "$python_bin" -m looped.diagnostics depth --config "$config" --source-root "$source_root" --output runs/mechanism_diagnostics/depth "$@" ;;
    pgd) phase 6 ;;
    sweeps) phase 7 ;;
    seeds) exec ./scripts/repeat_key.sh "$@" ;;
    arm)
        if [[ $# -lt 1 ]]; then printf 'Specify a study arm.\n' >&2; exit 2; fi
        arm="$1"; shift
        study --arm "$arm" "$@"
        ;;
    report) exec "$python_bin" -m looped.report_study --pilot-root "$source_root" "$@" ;;
    all)
        for stage in 1 2 3 4 5 6 7; do phase "$stage"; done
        "$python_bin" -m looped.report_study --pilot-root "$source_root"
        "$python_bin" -m looped.sweep_report
        ;;
    *) usage >&2; exit 2 ;;
esac
