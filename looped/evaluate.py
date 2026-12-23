"""Token-weighted full-sequence perplexity on a pinned WikiText-2 validation subset."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import pyarrow.parquet as pq
import torch

from looped.adapters.ifm_huginn import REVISION, load_ifm
from looped.losses import next_token_nll
from looped.model_adapter import resolve_device

DATASET_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
VALIDATION_SHA256 = '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'


def load_chunks(path, tokenizer, seq_len, sequences, *, expected_sha256=VALIDATION_SHA256):
    if seq_len < 2 or sequences < 1:
        raise ValueError('Need at least one sequence with two or more tokens')
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('WikiText-2 validation parquet differs from the pinned file')
    texts = pq.read_table(path, columns=['text'])['text'].to_pylist()
    tokens = tokenizer.encode('\n\n'.join(texts), add_special_tokens=False).ids
    if len(tokens) < seq_len * sequences:
        raise ValueError('Requested more full sequences than available')
    return torch.tensor(tokens[:seq_len * sequences], dtype=torch.long).reshape(sequences, seq_len)


def evaluate(args):
    device = resolve_device(args.device)
    model, tokenizer = load_ifm(args.artifact, depth=args.depth, device=device)
    chunks = load_chunks(args.data, tokenizer, args.seq_len, args.sequences)
    nll_sum = 0.0
    predicted_tokens = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, tokens in enumerate(chunks):
            batch = tokens.unsqueeze(0).to(device)
            logits = model(batch, example_ids=[index], seed=args.seed)
            nll, count = next_token_nll(logits, batch)
            nll_sum += float(nll)
            predicted_tokens += int(count)
            if not math.isfinite(nll_sum):
                raise RuntimeError(f'Non-finite NLL at example {index}')
            if (index + 1) % 8 == 0 or index + 1 == len(chunks):
                print(f'{index + 1}/{len(chunks)} sequences, running PPL {math.exp(nll_sum / predicted_tokens):.4f}', flush=True)
    elapsed = time.perf_counter() - started
    result = {'variant': 'dense', 'checkpoint': 'IFM/LoopedLM-P2-huginn-s-huginn-linear',
              'model_revision': REVISION, 'dataset': 'Salesforce/wikitext', 'dataset_revision': DATASET_REVISION,
              'dataset_config': 'wikitext-2-raw-v1', 'split': 'validation', 'subset': 'first contiguous full chunks',
              'tokenization': 'join rows with two newlines; no special tokens; independent non-overlapping chunks',
              'dataset_sha256': VALIDATION_SHA256, 'dtype': 'float32', 'device': str(device),
              'torch_version': torch.__version__, 'depth': args.depth, 'seed': args.seed,
              'sequence_length': args.seq_len, 'sequences': args.sequences, 'input_tokens': chunks.numel(),
              'predicted_tokens': predicted_tokens, 'nll_sum': nll_sum, 'nll': nll_sum / predicted_tokens,
              'perplexity': math.exp(nll_sum / predicted_tokens), 'elapsed_seconds': elapsed,
              'upstream_xllm_parity': 'pending CUDA'}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', default='artifacts/ifm')
    parser.add_argument('--data', default='artifacts/wikitext2/validation.parquet')
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--seq-len', type=int, default=128)
    parser.add_argument('--sequences', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output', default='runs/dense_wikitext2/summary.json')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
