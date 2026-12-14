"""Capture actual Transformers 4.57.3 speech logit processors on CUDA.

This qualifies the probability policy separately from native Philox draws;
it does not replace or monkeypatch torch.multinomial.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import torch
import transformers
from safetensors.torch import load_file
from transformers.generation.logits_process import (
    MinNewTokensLengthLogitsProcessor, RepetitionPenaltyLogitsProcessor,
    SuppressTokensLogitsProcessor, TemperatureLogitsWarper,
    TopKLogitsWarper, TopPLogitsWarper,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--synthesis-reference", type=Path, required=True)
    args = parser.parse_args()
    assert transformers.__version__ == "4.57.3"
    args.directory.mkdir(parents=True, exist_ok=True)
    saved = load_file(str(args.synthesis_reference / "reference-cuda.safetensors"))
    cases = []

    def capture(name, raw, temperature=.9, top_k=50, top_p=1., history=(), semantic=False, penalty=1.05, exact_mask=True):
        raw = torch.as_tensor(raw, dtype=torch.float32, device="cuda").reshape(1, -1)
        ids = torch.tensor([list(history)], dtype=torch.long, device="cuda")
        scores = raw.clone()
        if semantic:
            if history: scores = RepetitionPenaltyLogitsProcessor(float(penalty))(ids, scores)
            scores = MinNewTokensLengthLogitsProcessor(0, 2, 2150, device="cuda")(ids, scores)
            scores = SuppressTokensLogitsProcessor([i for i in range(2048, 3072) if i != 2150], device="cuda")(ids, scores)
        base = scores.clone()
        scores = TemperatureLogitsWarper(float(temperature))(ids, scores)
        if top_k: scores = TopKLogitsWarper(top_k)(ids, scores)
        if top_p < 1: scores = TopPLogitsWarper(float(top_p))(ids, scores)
        probabilities = scores.softmax(-1)
        def row(value):
            return [float(x) if math.isfinite(float(x)) else None for x in value[0].cpu()]
        cases.append(dict(name=name, raw=row(raw), base=row(base), filtered=row(scores),
            probabilities=row(probabilities), temperature=temperature, top_k=top_k, top_p=top_p,
            history=list(history), semantic=semantic, penalty=penalty, exact_mask=exact_mask))

    semantic = saved["speech.talker_logits"][13].float()
    positive = next(i for i, x in enumerate(semantic[:2048]) if x > 0)
    negative = next(i for i, x in enumerate(semantic[:2048]) if x < 0)
    for history in [(), (positive,), (positive, negative, positive)]:
        capture(f"semantic_history{len(history)}", semantic, history=history, semantic=True)
    capture("predictor_default", saved["speech.predictor_logits"][13, 9].float())
    capture("combined", [-3., -.6, .1, .7, 1.3, 2.1, 3.7, 4.6], temperature=.7, top_k=6, top_p=.8)
    capture("k_ties", [4., 3., 3., 0.], temperature=1., top_k=2)
    capture("k_max_ties", [4., 4., 3., 0.], temperature=1., top_k=1)
    capture("p_zero", [-2., -.5, .3, 1.4], temperature=1., top_k=0, top_p=0.)
    capture("p_one", [-2., -.5, .3, 1.4], temperature=1., top_k=0, top_p=1.)
    capture("p_tie_count", [0., 0., 0., 0.], temperature=1., top_k=0, top_p=.5, exact_mask=False)
    # Distinct scores at the actual CUDA cumulative boundary, and its neighbors.
    raw = torch.tensor([[-2., -.5, .3, 1.4]], dtype=torch.float32, device="cuda")
    cutoff = raw.softmax(-1).cumsum(-1)[0, 1]
    for name, threshold in [("below", torch.nextafter(cutoff, torch.tensor(float("-inf"), device="cuda"))),
                            ("exact", cutoff),
                            ("above", torch.nextafter(cutoff, torch.tensor(float("inf"), device="cuda")))]:
        capture(f"p_boundary_{name}", raw, temperature=1., top_k=0, top_p=1.-float(threshold))
    result = dict(torch=torch.__version__, transformers=transformers.__version__, device="cuda", cases=cases)
    (args.directory / "reference.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"TTS_SAMPLING_REFERENCE {len(cases)} actual CUDA processor cases", flush=True)


if __name__ == "__main__":
    main()
