# Ouro scaling feasibility and prepared comparisons

## Model and architecture

Official ByteDance/Ouro-1.4B, pinned Hub revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, BF16 weight SHA256 `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`. The checkpoint and source are in ignored `artifacts/ouro/`; its 2,869,336,434-byte safetensors file was verified. Source: https://huggingface.co/ByteDance/Ouro-1.4B . Separate `.venv-ouro` uses Python 3.10, PyTorch 2.7.0 and Transformers 4.55.0 (release configuration version, within the card's <4.56 recommendation). The existing `.venv` and Huginn weights/results are unchanged.

Ouro has 1,434,652,673 physical parameters; 24 recurrent transformer blocks, four UT passes (96 logical steering stages), 2048 hidden width, 16 attention heads, 5632 SwiGLU intermediate width, separate embedding/head, sandwich RMSNorm, and shared end-of-pass RMSNorm. The adapter directly dispatches the pinned official decoder blocks with their RoPE and causal mask; the final block of every pass includes shared exit norm. Adaptive/weighted exit and KV cache are disabled with the official final-step selection. Embedding, exit gate, normalization and head are frozen. Every transformer application is recurrent. `lqr_all` is therefore recorded as an alias of the loop-only scope, avoiding duplicate evidence.

## Real dense correctness gate (completed)

```sh
./scripts/run_ouro.sh dense-smoke
```

On M4 Pro, 24 GiB unified memory, BF16, T=4, context 16, 4 validation sequences (60 predicted tokens): native official logits and portable adapter logits matched exactly (max difference 0), zero intervention was identical, causal prefix invariance passed, and all 1,233,125,376 eligible core weights received finite gradients in a single checkpointed backward pass. No weights were updated. NLL 3.723034, PPL 41.3898. Sampled peak live MPS allocation 5.014 GiB, sampled driver allocation 6.175 GiB, peak process RSS 0.602 GiB. Checkpointed forward/backward 2.325 s, including synchronization and memory checks. The first native forward was cold, so its latency must not be compared directly with subsequent warmed forwards. RSS and driver allocation overlap on unified memory and are reported separately. Raw report: `runs/ouro_smoke/summary.json`.

## Matched selected-matrix optimizer feasibility (completed)

`configs/smoke_ouro.yaml` uses physical blocks 3, 11 and 19 (zero-indexed), matching the selected matrices across every arm. 50% 2:4 applies to 154,140,672 selected weights per physical copy, or approximately 5.37% of the full shared model's stored parameter values. Nonselected blocks are frozen and use common physical storage even in the unshared arm. A full-core unshared ADMM estimate with BF16 primal/moments, FP32 split and dual, gradients, mask and workspace is around 80 GiB; even full-core unshared PGD with FP32 master weights is roughly 39 GiB. Both exceed this Mac's budget. The three-layer scope is a feasibility comparison and cannot establish a full-core scaling trend.

The upstream momentum projection first took 84.61 seconds for the shared optimizer step. The faster Ouro-only groupwise comparison computes the same magnitude or objective-aware weighted squared score in FP32, selects the top two with deterministic ties and avoids a sort/index allocation. The matched optimized step took 1.64 s. Its NLL differed from upstream by 0.000616 in the one-step smoke. Huginn keeps its original projection. The initial slow result is retained in `runs/ouro_optimizer_smoke`; the interrupted old unshared run is incomplete. The optimized smoke saved each completed arm in `runs/ouro_optimizer_smoke_fast` / `runs/ouro_optimizer_smoke_fast_study`. The unshared guard initially hit 16.09 GiB driver allocation; clearing unused allocator cache before enforcing the limit allowed the same scope to finish at 15.07 GiB driver allocation after the step (16.12 GiB transient sampled peak, 14.91 GiB live peak). No allocator safeguards were disabled.

T=4, one step per phase, context 16, only 30 held-out predictions, rank 4. These numerical results are exclusively feasibility checks, not an accuracy comparison. ELSA and PGD recovery arms use the same projected shared checkpoint but must be compared within optimizer families. Recovered NLL percentage is relative to the dense-to-ELSA-shared NLL gap. Time is total optimization/calibration/validation phase time; overhead is three warmed median full-forward trials with versus without the controller on the same weights, including synthesis.

| Arm | NLL | PPL | Recovered NLL % | Peak driver GiB | Phase seconds | Controller overhead % |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 3.8841 | 48.62 | — | 3.20 | 5.43 | — |
| ELSA shared | 6.7117 | 821.93 | 0.0 | 6.14 | 3.22 | — |
| ELSA unshared | 6.6653 | 784.69 | 1.64 | 16.12 | 8.36 | — |
| Loop-specific LQR | 5.3035 | 201.03 | 49.80 | 6.29 | 30.08 | 174.3 |
| Fixed-loop LQR | 5.3054 | 201.42 | 49.73 | 6.24 | 16.00 | 113.4 |
| Shared low-rank adapter | 5.3165 | 203.66 | 49.34 | 6.18 | 5.81 | 17.8 |
| PGD plant only | 6.9516 | 1044.79 | -8.48 | 4.09 | 2.50 | — |
| PGD dense feedback | 6.9736 | 1068.03 | -9.26 | 4.25 | 18.62 | 145.9 |
| PGD 2:4 feedback with consistency | 6.9809 | 1075.93 | -9.52 | 4.25 | 17.55 | 94.0 |

The unshared model passed exact initial NLL parity (3.8841142). All final selected matrices attained feasible 2:4. The rank-4 LQR smoke is trained on a tiny sample, so no conclusion about LQR quality or control benefit follows. The 96-stage controller uses precomputed differentiable affine forecast-to-offset maps (tested against the original receding solves) and small CPU FP32 synthesis for MPS, with model execution on MPS. The finite-difference calibration uses a BF16-rounded perturbation and a sampled training SVD; later validation of the local model is needed.

## Full-core shared PGD (prepared and smoke-tested)

The chosen next experiment uses **all 1,233,125,376 recurrent Linear weights** with a shared plant. FP32 master PGD updates one matrix at a time, BF16 forward weights, no Adam/ADMM matrices, and checkpointed blocks with microbatch size 1. Initial magnitude projection enforces 2:4 on all matrices. Shared PGD trains a common warm-start checkpoint; the subsequent no-control, dense-feedback, fixed-loop LQR, shared low-rank adapter, projected Riccati, independent sparse feedback and Riccati-consistency recovery arms all load that same checkpoint and use identical SGD plant update steps. Sparse controller H uses actual projected feedback and conditional affine offsets; all recovery arms receive the same five-step fixed-support recovery. Sparse tensors remain dense storage on Metal, with no kernel speedup claim.

`./scripts/run_ouro.sh full-pgd-smoke` completed one real PGD step for the full core, then one step each of matched no-control, dense feedback and sparse consistency recovery. All final plant weights satisfied 2:4; independent H also satisfied 2:4. Full core eligibility means 616,562,688 zero weight values at nominal 50% (approximately 42.98% of all stored model parameter values). Sampled peak driver allocation was 11.29 GiB for the dense/sparse controller arms, live allocation was at most 10.76 GiB, and the PGD master state fit. See `runs/ouro_full_pgd_smoke`. The smoke's `pgd_lr=.01` produced very poor PPL and is a feasibility check only: dense NLL 3.8841, magnitude-pruned initial NLL 11.2763, one PGD initialization step NLL 10.8576, then one recovery step NLL 16.8628 (no control), 16.8480 (dense feedback), 16.8685 (sparse consistency). The 50-step experiment starts at the prior 2e-4 plant learning rate using FP32 master values; a matched plant LR and controller rank/LR sweep is prepared. No 50-step Ouro runs have been launched.

Commands after the feasibility gate, from `looped-elsa`:

```sh
./scripts/run_ouro.sh full-pgd
./scripts/run_ouro.sh full-pgd-sweep
```

The full PGD pilot writes `runs/ouro_full_pgd`; its sweep writes `runs/ouro_full_pgd_sweep`. The reduced ELSA pilot is separately prepared as `./scripts/run_ouro.sh pilot` with 3 selected physical blocks, but deferred by user choice. For CUDA select a new device/config/output root and rerun native smoke at the same depth and dtype. Full-core unshared cannot use the Mac budget estimate; no silent change of optimizer or pruning scope is made.

## Intermediate model comparison (prepared, weights not downloaded)

ARLoop-0.6B (`osunlp/ARLoop-0.6B`, Apache-2.0, public 180B-token pretrained checkpoint) is pinned at `5cd28f3dbf0d46a7f82f9d34b62aca42ac0ab039`; its two FP32 safetensors shards total 2,332,582,208 bytes. Source: https://huggingface.co/osunlp/ARLoop-0.6B . Only the small source and tokenizer/config were downloaded. It uses 18 shared physical layers and 3 recurrent passes, a token-dependent value embedding, tied head and pretrained stage-specific depth-attention queries. The ARLoop wrapper preserves the history of the initial embedding and recent residual blocks at actual execution and during teacher-forced residual evaluation. Control acts on the tokenwise residual accumulator immediately before the layer's routing, using the remaining history as conditioning. The reduced dynamics hold history fixed, so omitted couplings must be measured. No transformer prelude/coda exists. The value-embedding gate, embedding, route queries and norms stay frozen, and pruning selects attention and MLP Linear weights. Synthetic CPU logits and independently cloned outputs exactly matched the official implementation; synthetic MPS logits matched within 0.001953, and teacher-forced transitions matched exactly. The local Transformers 4.55 environment passed these source-level tiny tests; the model card recommends 5.22.0 and actual weight loading remains unverified.

At BF16 the estimated full-core PGD unshared plant (three copies of ~488M eligible weights) needs roughly 13 GiB live+workspace including FP32 master weights, whereas FP32 split/dual ADMM with moments is estimated above 24 GiB. Therefore prepare an optimizer-matched full-core PGD shared versus unshared comparison, plus the same shared-start direct and Riccati controller recovery arms. Do not conflate this with the reduced-scope Ouro ADMM comparison. Model-specific tokenizer means compare within-model NLL degradation/recovery and overhead rather than raw PPL across models. The ARLoop real dense gate and actual memory are still pending, and no scientific comparison has run.

```sh
./scripts/run_arloop.sh download     # explicit 2.33 GB download, verifies file hashes
./scripts/run_arloop.sh dense-smoke # reference parity and backward feasibility
./scripts/run_arloop.sh smoke       # one-step full-core optimizer feasibility gates
./scripts/run_arloop.sh pilot       # 50-step matched PGD comparisons only after gate
```

Outputs are isolated in `runs/arloop_*`. No 50-step runs, unsupported cache/generation tests, or CUDA sparse benchmarks have been launched. All prior IFM checkpoints/configs/metrics remain preserved.

### ARLoop real-model feasibility update

The downloaded ARLoop shards verified against the pinned digests. The initial cross-device all-element assertion was too strict for BF16 CPU/MPS drift. Actual adapter logits match the official model **exactly on MPS** across the four validation sequences, and exactly on CPU for the reference sequence. Same-device maximum difference is zero; the reference CPU/MPS sequence had mean absolute logit drift 0.02610, max 0.21875, identical top-token predictions and NLL difference 0.001927. The corrected dense gate enforces same-device native parity and records cross-device metrics separately. T=3, context 16, 60 predicted tokens gave NLL 3.61775, PPL 37.25363, finite checkpointed core gradients, 3.146 GiB peak sampled MPS driver allocation. Total parameters 583,138,944; eligible recurrent weights 488,374,272. The subsequent one-step full-core shared/unshared PGD and no-control/dense/sparse-controller recovery smokes all completed with 50% eligible sparsity. The unshared peak sampled driver allocation was 14.126 GiB and live allocation 13.425 GiB. Results are in `runs/arloop_smoke` and `runs/arloop_optimizer_smoke`. The 50-step pilot is ready and has not been started.
