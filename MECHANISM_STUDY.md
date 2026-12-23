# Mechanism study

The priority is to compare LQR with directly optimized activation interventions and to isolate mask/weight recovery. The original five pilot runs are retained in `runs/pilot_ifm`. All matched recovery arms load the same shared ELSA checkpoint (51,904,512 eligible recurrent weights, 50% 2:4 sparsity), start at NLL 4.6315958386, and receive 50 additional updates on the same train chunks, seed 42, T=3, context 64 and 2,016 validation predictions. The original dense-initialized shared and unshared baselines received 50 updates; their recovery results should not be compared to 100-update arms without accounting for that budget. `runs/mechanism/source_audit.json` records the source checkpoint digest and initial NLL check.

## Unified launcher

From the ELSA checkout:

```sh
./scripts/run_studies.sh help
./scripts/run_studies.sh shared-to-unshared
./scripts/run_studies.sh budget
./scripts/run_studies.sh ablations
./scripts/run_studies.sh report
```

`run_studies.sh` also supports `priority`, `adapters`, `diagnostics`, `verify`, `depth`, `pgd`, `sweeps`, `seeds`, `arm NAME [FLAGS]`, and `all`. The `all` command runs all prepared phases, including long sweeps. It does not run the separate multi-seed command. The unified launcher was checked with `help`, `priority` (all seven previously completed jobs skipped), and `report` (figures regenerated). Training commands retain the existing tqdm bars, JSONL logs and checkpoint outputs.

## Launch the priority experiment

```sh
./scripts/mechanism_study.sh configs/pilot_ifm.yaml
```

Runs sequentially with tqdm progress and skips completed identical configurations. New outputs are under `runs/mechanism`; the existing pilot is unchanged. Validation NLL is recorded on the projected split every ten steps. ADMM primal and scaled dual residual RMS are logged at projection updates. Final evaluation uses the upstream primal projection. For steering arms, the exported sparse plant is also evaluated with intervention disabled. Controller-only training freezes all plant tensors; fixed-mask recovery updates surviving entries and the controller; joint recovery updates mask support via ADMM and alternates feasible-split controller updates. Direct adapters use `u = V H_{layer,pass} C h + V b` for the matched-basis arms with a common learned input projection C. ActAdd learns width-dimensional vectors. No forecast or observer losses are applied to direct methods because they have no such estimators. Their outer objective uses next-token CE plus correction energy normalized by rank, with zero interventions outside the recurrent core. Full output-basis adapters are separately available and have larger parameter budgets.

## Remaining study launcher

`./scripts/remaining_matrix.sh PHASE [config] [source-root]` is a sequential dispatcher. Run phases individually after interpreting earlier results. No multi-hour sweep has been automatically launched.

| Phase | Prepared command / experiment | Details |
|---|---|---|
| 1 | `./scripts/remaining_matrix.sh 1` | Verify saved checkpoints and controller-disabled inference; shared-to-unshared parity; 25/50/100/200-step dense-init budget sweep for both ELSA variants, with separate 10-step fixed-mask recovery; Jaccard heatmaps |
| 2 | `./scripts/remaining_matrix.sh 2` | Priority matched controls and direct adapters, then full output-basis adapter alternatives |
| 3 | `./scripts/remaining_matrix.sh 3` | Matched full LQR with a mid-run dynamics refresh, fixed costs, no affine disturbance compensation, static targets, fixed dynamics, and perpendicular residual penalty extension; shared diagonal, stage-specific full, and scaled identity-cost sweep |
| 4 | `./scripts/remaining_matrix.sh 4` | Held-out teacher-forced disturbance spectra, principal angles, tracking error per stage, reduced-model prediction error, original unshared mask Jaccard |
| 5 | `./scripts/remaining_matrix.sh 5` | Depth sweep at T=1–5; for stage-specific policies reuse the final trained pass of each physical block at unseen passes with original planning horizon; no new parameters |
| 6 | `./scripts/remaining_matrix.sh 6` | Matched SGD/PGD plant baseline and dense controller, projected Riccati gain STE, independent projected H and consistency-penalty sweep. Sparse conditional affine offset implemented and tested against dense Riccati when H=K. |
| 7 | `./scripts/remaining_matrix.sh 7` | Rank 4–128, integer calibration sequence counts 1/2/4 (current count=2), unstructured ELSA budget sweep at 30–80% in distinct directories; plots via `python -m looped.sweep_report` |

The T=5 training configuration is `configs/pilot_ifm_depth5.yaml`; train its own baselines first using `./scripts/train_four.sh configs/pilot_ifm_depth5.yaml`. For evaluation at 1/3/5/8/10 loops, use `python -m looped.diagnostics depth --config configs/pilot_ifm_depth5.yaml --source-root runs/pilot_ifm_depth5 --depths 1 3 5 8 10 --output runs/depth5_diagnostics`.

`./scripts/repeat_key.sh 42 43 44` prepares independent pretrained-weight initialization and training for each seed, in isolated paths. `python -m looped.seed_summary` reports replicate means and sample standard deviations. These runs are not yet performed. The pinned test parquet has been downloaded and remains unused. `python -m looped.final_test --config CONFIG --variant VARIANT --checkpoint WEIGHTS --output REPORT.json` is the explicit final-test evaluator after validation-based selection.

The fixed SVD basis was already the default, and the original objective had no perpendicular loss. The selectable `lqr_perp` extension adds teacher-forced perpendicular residual loss to the primal weight update, identified separately from the original method. A learnable orthogonal basis extension, fused sparse policy, depth-conditioned controller, richer intervention-scale linearity sweep, and NVIDIA packing/profiling still need implementation or verification. Phase 7 initially sweeps the unstructured **plant baseline** only; matching controller recovery from each sparsity checkpoint is a follow-on. Phase 6 also has a configured ten-step fixed-support recovery phase, including frozen gain support, but the full suite is unrun. Do not interpret it as measured sparse-kernel acceleration. The prepared launchers do not constitute completed runs.

All original and new measurements are provisional native-PyTorch IFM-adapter results pending independent parity with official xLLM CUDA logits. Model and dataset revisions remain pinned. CUDA kernel benchmarking and scaling to larger checkpoints remain deferred.

## Completed priority results

All seven new runs finished at exactly the same initial NLL (4.6315958386), validated against the existing shared sparse checkpoint. The checkpoint SHA-256 at audit was `9bd9ada3f609fa7ffea3f336c265c915308047c4f511c8960dbda025d6aad88b` (see machine-readable audit for the verified digest). Every final plant was 50% sparse in eligible weights. The original five checkpoints reloaded and reproduced their recorded NLL exactly; all verified 2:4. The held-out comparison uses 2,016 predictions at T=3, seed 42.

| Recovery variant (same sparse start) | Plant updates | PPL enabled | PPL disabled |
|---|---:|---:|---:|
| ELSA recovery | 50 | 83.598 | 83.598 |
| Static ActAdd shared | 50 | 83.762 | 83.760 |
| ActAdd loop-specific | 50 | 83.667 | 83.785 |
| Low-rank adapter shared | 50 | 83.761 | 83.637 |
| Low-rank adapter loop-specific | 50 | 83.858 | 83.556 |
| Fixed-loop LQR (prior run) | 50 | 84.447 | 84.149 |
| Loop-specific LQR (prior run) | 50 | 82.409 | 82.277 |
| All-layer LQR (prior run) | 50 | 85.706 | 82.693 |
| LQR controller-only | 0 | 103.082 | 102.678 |
| LQR fixed-mask weight and controller recovery | 50 | 89.760 | 89.910 |

Same-base ELSA recovery alone recovers 74.73% of the original dense-to-shared NLL degradation. Loop LQR gains an additional 0.01433 NLL (1.42% PPL reduction) over ELSA with matched plant-update counts. Disabling loop LQR at inference yields still lower PPL on those same trained weights. All-layer LQR's deployed controller accounts for a substantial quality degradation in this pilot. Controller-only recovery does not improve PPL over the unchanged sparse plant. Joint mask/weight optimization appears important, but inference-time steering has no demonstrated benefit under these settings. The direct adapter results are similar to the matched ELSA recovery baseline. These are single-seed, small-validation-sample observations, not statistical evidence of superiority.

Original unshared recurrent masks have off-diagonal mean Jaccard 0.9379 (range 0.9008–0.9604), with attention mean 0.9303 and MLP mean 0.9480. At the current budget the unshared masks remain very similar, despite distinct weights and optimizer state. Mask plots and CSV are under `runs/mechanism_diagnostics/masks`.

On eight held-out validation sequences (512 input tokens), the mean per-recurrent-stage rank-8 disturbance energy was approximately 55.3% for initial ELSA shared, 55.4% for ELSA recovery, 53.6% for joint loop LQR, and 55.3% for controller-only LQR. This stage-local held-out energy is a different metric from the global training calibration energy of 85.55%. No concentration into a more rank-8-compressible disturbance subspace has been established. Tracking and linearity curves and principal angles are available in `runs/mechanism_diagnostics/activations`. Relative mean stage tracking error was 0.106 for ELSA recovery and 0.099 for loop LQR, compared to 0.083 for fixed-loop LQR; lower tracking error did not imply lower NLL for these arms.

One real-checkpoint smoke step plus one fixed-support recovery step for `pgd_sparse_consistent` completed on MPS at rank 4, preserving plant/gain 2:4 feasibility. It is a correctness test only, with 30 validation predictions. The full PGD sweep remains unrun.

Figures and aggregate results: `runs/mechanism_report/comparison.csv`, `perplexity.png`, `controller_effect.png`, `learning_curves.png`. Controller-disabled checkpoint verification: `runs/mechanism_diagnostics/verify/checkpoint_verification.csv`.

Shared-to-unshared initialization was also verified on the real sparse checkpoint. Cloning each recurrent pass into independent storage reproduced exactly NLL 4.631595838637579 and PPL 102.67779062069485 on all 2,016 validation predictions, with matching logits in a checked example. The subsequent 50-step unshared optimization remains queued in phase 1. See `runs/mechanism_diagnostics/verify/shared_to_unshared_initial.json`.
