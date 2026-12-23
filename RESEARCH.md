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
