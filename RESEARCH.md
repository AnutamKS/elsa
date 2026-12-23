# Looped control research implementation

The initial implementation uses official ELSA at `03322d677f5e585e540dd660a9357806b1d4dc43` on branch `research/looped-control`. The original `main.py` remains the upstream CUDA/FSDP entry point; the new portable runner uses the upstream optimizer and projection directly. Upstream ELSA has no LICENSE file in this revision. Confirm redistribution terms before publishing a fork.

## Reproducible local environment

The Mac smoke environment is native arm64 CPython 3.10.21 with PyTorch 2.7.0, NumPy 2.2.5, safetensors 0.5.3 and tokenizers 0.20.3. `requirements-portable.lock` is the observed installed package freeze. The original `requirements.txt` contains CUDA-only dependencies including NVIDIA libraries, Triton and DeepSpeed; it is retained for the upstream path. A separate CUDA research lock is pending a suitable PC.

From this directory, the following commands were exercised on the Mac:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m looped.run_matrix --config configs/smoke_tiny.yaml --device cpu
.venv/bin/python -m looped.trainer --config configs/smoke_tiny.yaml --variant elsa_shared --device mps
.venv/bin/python -m looped.trainer --config configs/smoke_tiny.yaml --variant elsa_unshared --device mps
.venv/bin/python -m looped.check_ifm --device cpu
.venv/bin/python -m looped.check_ifm --device mps
```

For a fresh arm64 environment, create a Python 3.10 venv, then install `requirements-portable.lock`. `--device auto` selects CUDA, MPS, then CPU, and an explicit unavailable device fails. The sandbox may require native Metal access for MPS to be visible. Runs and downloaded weights stay outside version control in `runs/` and `artifacts/`.

## Source and architecture checks

- ELSA projection (`lib/utils.py`) prunes the smallest N magnitudes per consecutive M columns of each row. Its momentum mode is intended to use `importance * weight**2` and final projection uses primal W with the current importance. The upstream implementation had an indentation error which left `z_metric` undefined for ordinary tensor importance. We corrected that one line and tested the distinct momentum and magnitude selections. The optimizer retains upstream primal, split and dual updates, including the first update at current step zero. No auxiliary substitution is used for the final projection.
- `lib/optimizers.py` imports torchao only for quantized optimizer classes; `lib/utils.py` allows the FP32 code path without torchao or Transformers. Upstream optional quantized paths and FSDP remain untested locally. The portable bridge uses Adam, FP32 split and dual, constant rho, matched linear LR decay, gradient clipping before the proximal term, and freezes non-eligible parameters. The default core-only scope is an intentional research adaptation.
- `looped/adapters/tiny.py` implements explicit stages and recurrent injection; the toy runner uses random synthetic tokens for correctness. Held-out data are the last separately generated batch. The tiny optimizer tests never access downloaded weights. Projection tie handling in `looped/masks.py` is deterministic for PGD, while upstream ELSA uses `topk` with native tie behavior.
- IFM Huginn-Linear release revision `b80bd65d26d650f3a3c6be89c8357a056f594f31` has Apache-2.0 LICENSE and NOTICE in its native artifact. Its manifest pins 41 BF16 tensors, a 611,878,992-byte safetensors file, and tokenizer. The matching source inspected was xllm-loop `755c7b3a91081fe0f83500eabd53bd2490b8b745` (Apache-2.0). Source and release links: https://github.com/ifm-ai/xllm-loop and https://huggingface.co/IFM/LoopedLM-P2-huginn-s-huginn-linear .
- The native xLLM `paper_part2.artifacts.load_artifact` imports model-building dependencies and its builder explicitly constructs on CUDA. The xLLM package requires compiled CUDA extensions even for group RMS norm. The local portable adapter verifies pinned manifest/file SHA256, loads the native safetensors by strict key matching, and implements the supported release configuration with PyTorch SDPA, interleaved RoPE, grouped-query attention, offset RMSNorm weights, SwiGLU, linear injection of recurrent state and prelude output, parameterless RMS after each recurrent pass, and the independent pretrained token head. It uses full-sequence causal attention and FP32, and reproduces the source's deterministic example-ID initial state formula on CPU for cross-device consistency. Augmented conditioning is exposed in capture. The portable adapter is a source-based implementation and exact xLLM-logit parity remains **unverified** until it can be run against the CUDA reference. The official configuration defaults to five loops. Three loops were used for the smoke check.

## Observed initial tests

Six CPU unit tests passed under the isolated Python 3.10 environment, covering shared versus per-pass storage and logits, T=1 clone equivalence, zero intervention, causal invariance, 2:4 support and PGD support changes, label shifting and upstream magnitude versus momentum projection, split/dual state and final projection.

The real checkpoint loaded successfully with 305,937,408 parameters on CPU and MPS. The five-token input `The capital of France is` produced finite `[1, 5, 64256]` logits at T=3. Dense shared and cloned logits and zero-intervention outputs matched on both devices. Approximate elapsed time, including load, verification and clone checks, was 1.90 seconds CPU and 3.41 seconds MPS. These are diagnostic elapsed times, not benchmark latencies.

Matched three-step toy baseline results at seed 0, T=3, momentum projection, 30 held-out predicted tokens:

| Variant | CPU initial NLL | CPU final NLL | MPS final NLL | Eligible weights | Eligible zeros |
|---|---:|---:|---:|---:|---:|
| dense | 7.619957 | 7.619957 | 7.619957 (initial baseline) | 4096 | 0 |
| elsa_shared | 7.619957 | 7.191263 | 7.191263 | 4096 | 2048 |
| elsa_unshared | 7.619957 | 8.325328 | 8.325329 | 12288 | 6144 |

The shared model has 9,696 distinct parameters; the unshared has 18,336. These results debug the optimizer and depth-sharing logic. There is no scientific accuracy claim from synthetic tokens or three optimizer steps. Dense-zero storage on MPS provides no 2:4 kernel acceleration.

## Pending milestones

Complete upstream IFM parity on CUDA, check CPU/MPS operator capabilities and a real backward pass, then measured three-arm real-checkpoint training with pinned train/validation/test data. Full checkpoint/resume, actual fixed-mask recovery, teacher cache, dynamics and LQR/observer, sparse gains, matched PGD arms, real export and packed CUDA timing are subsequent milestones. The current runner intentionally accepts the three baseline IDs and synthetic model only while the real adapter parity and resource checks remain pending.

## Dense checkpoint perplexity pilot

Evaluated the unpruned checkpoint on the pinned Salesforce WikiText-2 raw validation split (`b08601e04326c79dfdd32d625aee71d232d685c3`, validation parquet SHA-256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`). The local evaluator joins raw text rows with two newlines, tokenizes with the release tokenizer without special tokens, and scores the first contiguous, non-overlapping full chunks with independent recurrent initial states (example IDs 0 through N-1, seed 42). Cross-entropy excludes the first token of each chunk and perplexity is exponentiated token-weighted mean NLL. Training and test splits were unused. This is a provisional portable-adapter baseline; independent native xLLM parity remains pending.

| Device | Loops | Context | Predicted tokens | Mean NLL | PPL |
|---|---:|---:|---:|---:|---:|
| MPS | 3 | 128 | 4,064 | 4.033354 | 56.4499 |
| MPS | 5 | 128 | 4,064 | 3.989716 | 54.0395 |
| CPU | 5 | 128 | 4,064 | 3.989672 | 54.0371 |
| MPS | 5 | 512 | 32,704 | 3.474619 | 32.2855 |

At context 128, the five-loop MPS evaluation took 1.72 seconds, and CPU PPL agreed within 0.0024. At context 512 the larger subset took 8.04 seconds. The 512-context run also changes the subset size and cannot isolate the context-length effect. Results are saved as JSON under `runs/dense_wikitext2/`.

Reproduce the observed experiments from the checkout (the pinned validation parquet is at `artifacts/wikitext2/validation.parquet`):

```sh
.venv/bin/python -m looped.evaluate --device mps --depth 5 --seq-len 128 --sequences 32 --output runs/dense_wikitext2/validation-t5-mps.json
.venv/bin/python -m looped.evaluate --device mps --depth 3 --seq-len 128 --sequences 32 --output runs/dense_wikitext2/validation-t3-mps.json
.venv/bin/python -m looped.evaluate --device cpu --depth 5 --seq-len 128 --sequences 32 --output runs/dense_wikitext2/validation-t5-cpu.json
.venv/bin/python -m looped.evaluate --device mps --depth 5 --seq-len 512 --sequences 64 --output runs/dense_wikitext2/validation-t5-512-mps.json
```

## Four-arm real-checkpoint launcher

```sh
./scripts/train_four.sh configs/smoke_ifm.yaml
./scripts/train_four.sh configs/pilot_ifm.yaml
```

The launcher runs sequentially, uses a `tqdm` bar with current CE and device allocation for each training arm, and shows validation, teacher-cache and dynamics-calibration progress. Set `PYTHON_BIN` to override the local isolated Python. The pilot defaults to 50 steps per optimization phase, batch size 1, context 64, T=3, rank 8, 2:4 momentum projection of recurrent Linear weights only, constant ADMM rho and linear LR decay. The smoke config uses one step and two short validation sequences to test the actual path. For a longer run, use a different `output_dir`; completed variants with the same config are skipped.

The four variants are `elsa_shared`, `elsa_unshared`, `lqr_loop`, and `lqr_all`. Both steering variants initialize from the same shared ELSA projection and add an equally sized recovery phase. The shared and unshared pruning phases use identical train chunks, steps and settings. The additional steering recovery phase means baseline-versus-steering comparisons currently include added training budget; a matched no-controller continued-ADMM recovery control is still needed for hypothesis testing. Validation uses the same fixed split and examples across variants. The pilot plots no claims from the one-step smoke.

ADMM uses the upstream optimizer with batched complete-group top-k for the same objective-aware projection. A regression verifies the grouped selection against the original group loop. Each steering arm caches frozen dense stage states to disk, unloads dense weights by loading the sparse shared checkpoint, initializes the rank-r basis from training residual SVD and estimates per-stage reduced Jacobians using central finite differences with shared-token perturbations. Dynamics compose the recurrent exit norm and subsequent injection with the preceding block, keeping the teacher anchor fixed when estimating core transitions; coupling through the changed prelude anchor and cross-token Jacobians are approximations. The affine Riccati solver uses differentiable FP32 solves (explicit CPU transfer on MPS for small matrices), normalized SPD costs, causal stage-conditioned disturbance forecasts and error innovation. Alternating updates use dense primal W for the plant step and feasible Z for controller updates with fresh projected residual targets. The end uses the upstream final primal projection and refreshes dynamics before teacher-free validation. Final eligible tensors and the controller state are stored in `weights.pt`; JSONL training metrics and `summary.json` are written per arm.

The launcher is an initial research pilot. Full optimizer-state resume, fixed-support recovery, independent held-out error-model diagnostics, matched-recovery ablations, sparse feedback-gain arms, official IFM parity and kernel acceleration are outstanding. The MPS memory limit records driver allocation at step boundaries. It does not measure total process plus GPU peak. The script will stop on detected non-finite loss, unsupported device or breached device-memory budget.

### Observed four-arm MPS smoke

The command `./scripts/train_four.sh configs/smoke_ifm.yaml` completed all four variants sequentially on the real checkpoint in FP32 (T=3, one 16-token training sequence, two 16-token validation sequences, one optimizer step per phase, rank 4). Each arm achieved 0.5 eligible-weight sparsity. The tiny validation sample and one update are only a wiring/feasibility test; values are not usable estimates of scientific pruning quality.

| Variant | Initial PPL | Final PPL | Device GiB after training step | Total distinct plant parameters |
|---|---:|---:|---:|---:|
| elsa_shared | 165.42 | 8914.85 | 3.30 | 305,937,408 |
| elsa_unshared | 165.42 | 4601.04 | 6.18 | 409,758,720 |
| lqr_loop | 8914.85 | 2992.64 | 3.30 | 305,937,408 |
| lqr_all | 8914.85 | 2987.74 | 3.30 | 305,937,408 |

The real MPS shared step took 25.90 s and the unshared step 73.81 s, including initial ADMM projection and device initialization. These are observed smoke timings, not latency benchmarks. The steering arms used six and eight actuated stages, respectively, at T=3. Nine CPU unit tests passed, including the scalar affine-control sign, SPD/finite gradients, and batched projection parity with the original per-group loop.

## Fixed across loops controller ablation

Run the new arm alone from the existing shared ELSA checkpoint and teacher cache, using exactly the existing pilot settings:

```sh
.venv/bin/python -m looped.fit_ifm --config configs/pilot_ifm.yaml --variant lqr_loop_fixed
```

This arm shares one controller per physical recurrent block across all passes. It averages the projected dynamics across applications of each block and uses a fixed periodic planning horizon equal to the number of recurrent stages. The gain, affine disturbance-to-offset map, forecast head and error-innovation head are identical across passes of that block. The correction still depends on causal current hidden features and estimated error. Prelude and coda are unactuated. Forecast supervision is restricted to the intersection of the fixed planning horizon with the actual remaining stages; the periodic policy extrapolates beyond the final stage at late passes. This is a deliberately pass-invariant policy approximation, including a changed treatment of the terminal boundary relative to the original stage-specific finite-horizon controller.

The arm shares the ELSA initialization, training data, optimizer, rank, recovery step count and loop-only scope with `lqr_loop`. It has fewer controller parameters by design and is intended as a diagnostic of iteration-specific policy flexibility. The existing `train_four.sh` keeps its original four-arm order; the new arm can be launched separately without retraining the completed runs.

Observed result on MPS with the existing 50-step pilot config: `lqr_loop_fixed` started at PPL 102.6778 and finished at PPL 84.4473 (NLL 4.436128; 2,016 predicted validation tokens), retaining 50% eligible recurrent-weight sparsity and using 14,504 trainable controller parameters. Wall time was 130.13 seconds. The existing stage-specific loop controller finished at PPL 82.4085 (NLL 4.411689), and the all-layer policy at PPL 85.7064. Fixed-loop control recovered approximately 71.1% of the dense-to-shared NLL degradation compared with 79.9% for stage-specific loop control. These are matched recovery-budget, single-seed results on the same small validation sample. The fixed-horizon terminal approximation and differing controller capacity should be considered when interpreting the gap. The matched extra-step no-controller control is still pending.

## Mechanism experiments

See [MECHANISM_STUDY.md](MECHANISM_STUDY.md) for the matched same-checkpoint recovery study, controller-disabled evaluation, activation diagnostics, observed findings, and sequential remaining-matrix launchers.

## Scaling targets

See [OURO_SCALING.md](OURO_SCALING.md) for Ouro dense and optimizer feasibility, full-core matched PGD preparation, and the separate prepared ARLoop-0.6B comparison. The larger-model experiments use isolated output directories and feasibility gates.
