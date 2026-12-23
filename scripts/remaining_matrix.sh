#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase="${1:-}"
config="${2:-configs/pilot_ifm.yaml}"
source_root="${3:-runs/pilot_ifm}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
study() { "$python_bin" -m looped.study --config "$config" --source-root "$source_root" "$@"; }
diag() { "$python_bin" -m looped.diagnostics "$1" --config "$config" --source-root "$source_root" --output "runs/mechanism_diagnostics/$1"; }
case "$phase" in
  1)
    diag verify
    study --arm shared_to_unshared
    for steps in 25 50 100 200; do
      for arm in elsa_shared_budget elsa_unshared_budget; do
        study --arm "$arm" --steps "$steps" --fixed-mask-recovery-steps 10 --output-root runs/budget_sweep
      done
    done
    diag masks
    ;;
  2)
    ./scripts/mechanism_study.sh "$config" "$source_root"
    for arm in adapter_shared_full adapter_loop_full; do study --arm "$arm"; done
    ;;
  3)
    # Mid-recovery dynamics refresh at 25 steps so fixed-dynamics is a distinct ablation.
    for arm in lqr_joint lqr_fixed_costs lqr_no_disturbance lqr_static_residuals lqr_fixed_dynamics lqr_perp; do
      study --arm "$arm" --refresh-interval 25 --output-root runs/component_ablation
    done
    for arm in lqr_diagonal_costs lqr_loop_costs; do study --arm "$arm" --output-root runs/cost_ablation; done
    for r in 0.1 1 10; do study --arm lqr_identity_costs --r-scale "$r" --output-root runs/cost_ablation; done
    ;;
  4) diag masks; diag activations ;;
  5) diag depth ;;
  6)
    for arm in pgd_plant pgd_dense pgd_projected_k pgd_sparse_h; do study --arm "$arm" --fixed-mask-recovery-steps 10 --output-root runs/pgd_sweep; done
    for mu in 0 0.01 0.1 1 10; do study --arm pgd_sparse_consistent --mu "$mu" --fixed-mask-recovery-steps 10 --output-root runs/pgd_sweep; done
    ;;
  7)
    for rank in 4 8 16 32 64 128; do study --arm lqr_joint --rank "$rank" --output-root "runs/rank_sweep/rank-$rank"; done
    for calibration in 1 2 4; do study --arm lqr_joint --calibration-sequences "$calibration" --output-root "runs/calibration_sweep/n-$calibration"; done
    for sparsity in 0.3 0.5 0.6 0.7 0.8; do
      study --arm elsa_shared_budget --pattern unstructured --sparsity "$sparsity" --output-root "runs/unstructured_sweep/sparsity-$sparsity"
    done
    ;;
  *) printf 'Usage: %s {1|2|3|4|5|6|7} [config] [source-root]\n' "$0" >&2; exit 2 ;;
esac
