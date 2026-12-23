import argparse
import json
import time
import torch

from looped.adapters.ifm_huginn import load_ifm
from looped.model_adapter import resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', default='artifacts/ifm')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--depth', type=int, default=3)
    args = parser.parse_args()
    device = resolve_device(args.device)
    start = time.perf_counter()
    model, tokenizer = load_ifm(args.artifact, depth=args.depth, device=device)
    tokens = torch.tensor([tokenizer.encode('The capital of France is').ids], device=device)
    with torch.no_grad():
        logits = model(tokens, example_ids=[17])
        assert torch.isfinite(logits).all()
        clone = model.unroll()
        torch.testing.assert_close(logits, clone(tokens, example_ids=[17]))
        torch.testing.assert_close(logits, model(tokens, lambda s, h: torch.zeros_like(h), example_ids=[17]))
    print(json.dumps({'device': str(device), 'depth': args.depth, 'tokens': tokens.tolist(),
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'logits_shape': list(logits.shape), 'dense_clone_parity': True,
                      'zero_intervention_parity': True, 'elapsed_seconds': time.perf_counter()-start,
                      'upstream_xllm_parity': 'pending CUDA'}))


if __name__ == '__main__':
    main()
