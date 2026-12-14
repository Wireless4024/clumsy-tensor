"""Seeded Qwen3-ASR transcript backward on one synthetic 16 kHz clip, without downloads."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3ASRConfig, Qwen3ASRFeatureExtractor, Qwen3ASRForConditionalGeneration
from qwen3_asr import tiny_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, help='new fixture directory')
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=False)
torch.manual_seed(923)
torch.backends.cuda.matmul.fp32_precision = 'ieee'
torch.backends.cudnn.conv.fp32_precision = 'ieee'
cfg = tiny_config(Qwen3ASRConfig().to_dict())
ck = root / 'model'
Qwen3ASRForConditionalGeneration(cfg).to(torch.bfloat16).save_pretrained(ck)
model = Qwen3ASRForConditionalGeneration.from_pretrained(
    ck, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
wave = (0.2 * np.sin(2*np.pi*220*np.arange(8000)/16000)).astype(np.float32)
features = Qwen3ASRFeatureExtractor()(wave, sampling_rate=16000, padding='longest', return_attention_mask=True, return_tensors='pt')
mel = features.input_features.bfloat16()
mask = features.attention_mask.cuda()
assert mask.sum().item() == 50 and mel.shape == (1, 128, 100)
# Seven audio rows, a prompt terminator, then two known fixture transcript IDs.
# The last three input positions predict those IDs and EOS, shifted exactly once.
ids = torch.tensor([[4] + [120]*7 + [5, 11, 12]], device='cuda')
targets = torch.tensor([11, 12, 1], device='cuda')
logits = model(input_ids=ids, input_features=mel.cuda(), input_features_mask=mask, use_cache=False).logits[0, -3:]
loss = torch.nn.functional.cross_entropy(logits.float(), targets)
loss.backward()
ref = {'features':mel[0].contiguous(), 'logits':logits.detach().cpu().contiguous(), 'loss':loss.detach().cpu()}
for name, p in model.named_parameters():
    assert p.grad is not None and p.grad.isfinite().all(), name
    ref['grad.' + name] = p.grad.detach().cpu().contiguous()
for key in ['model.audio_tower.conv2d1.weight','model.multi_modal_projector.linear_2.weight','model.language_model.embed_tokens.weight']:
    assert ref['grad.'+key].count_nonzero(), key
save_file(ref, str(root / 'transcript.safetensors'))
print(f'HF CUDA loss={loss.item():.9g}, {len(ref)-3} finite named gradients; conv, audio projector and tied head nonzero')
