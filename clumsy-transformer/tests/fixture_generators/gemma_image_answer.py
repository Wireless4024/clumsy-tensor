"""Single-real-row, tiny seeded HF reference. No pretrained model or production tokenizer."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (
    Gemma4ForConditionalGeneration, Gemma4ImageProcessor,
    Qwen3_5ForConditionalGeneration, Qwen2VLImageProcessor,
)

from gemma_image_checkpoint import create

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('manifest', type=Path, help='single-row JSONL from mnist_image_row')
parser.add_argument('output', type=Path, help='new reference fixture directory')
parser.add_argument('--family', choices=('gemma4', 'qwen3_5'), default='gemma4')
args = parser.parse_args()
work = args.output
work.mkdir(parents=True, exist_ok=False)
qwen = args.family == 'qwen3_5'
checkpoint = work / ('qwen' if qwen else 'gemma4-visual')
torch.set_num_threads(1)
torch.backends.cuda.matmul.fp32_precision = 'ieee'
tokenizer = create(checkpoint, args.family)
cls = Qwen3_5ForConditionalGeneration if qwen else Gemma4ForConditionalGeneration
model, info = cls.from_pretrained(
    checkpoint, dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True, output_loading_info=True)
assert not any(info[key] for key in ('missing_keys', 'mismatched_keys', 'error_msgs')), info
model = model.cuda().eval()
if qwen:
    processor = Qwen2VLImageProcessor.from_pretrained(checkpoint, local_files_only=True)
else:
    config = json.loads((checkpoint / 'processor_config.json').read_text())['image_processor']
    processor = Gemma4ImageProcessor(**config)
manifest = args.manifest
row = json.loads(manifest.read_text())
prompt = row['question'] + ' Answer: '
prompt_ids = tokenizer.encode(prompt).ids
answer_ids = tokenizer.encode(row['answer']).ids
assert len(answer_ids) == 1 and tokenizer.id_to_token(answer_ids[0]) == row['answer'] and 3 not in prompt_ids
# Both tiny processors disable resize. This view fits either patch/merge grid.
with Image.open(manifest.parent / row['image']) as image:
    resized = image.convert('RGB').resize((24, 24), Image.Resampling.BILINEAR)
processed = processor(images=resized, return_tensors='pt', device='cpu')
cfg = model.config
if qwen:
    rows = int(processed['image_grid_thw'][0].prod()) // cfg.vision_config.spatial_merge_size**2
    start, end = cfg.vision_start_token_id, cfg.vision_end_token_id
    input_keys = ('pixel_values', 'image_grid_thw')
    selected = ['model.visual.blocks.0.attn.qkv.weight', 'model.visual.merger.linear_fc2.weight',
                'model.language_model.layers.1.self_attn.q_proj.weight']
    (work / 'sample.json').write_text(json.dumps({'prompt': prompt, 'answer': row['answer']}))
else:
    rows = int(processed['num_soft_tokens_per_image'][0])
    start, end = cfg.boi_token_id, cfg.eoi_token_id
    input_keys = ('pixel_values', 'image_position_ids')
    selected = ['model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight',
                'model.embed_vision.embedding_projection.weight', 'model.language_model.layers.0.self_attn.q_proj.weight']
ids = [cfg.text_config.bos_token_id, start, *([cfg.image_token_id] * rows), end, *prompt_ids, *answer_ids]
ids = torch.tensor([ids], device='cuda')
labels = torch.full_like(ids, -100)
labels[0, -1] = answer_ids[0]
kwargs = {key: processed[key].cuda() for key in input_keys}
if qwen:
    kwargs['mm_token_type_ids'] = (ids == cfg.image_token_id).long()
out = model(input_ids=ids, labels=labels, use_cache=False, **kwargs)
manual = torch.nn.functional.cross_entropy(out.logits[:, -2].float(), labels[:, -1])
assert torch.equal(manual, out.loss), (manual, out.loss)
out.loss.backward()
expected = {n: x for n, x in model.named_parameters() if x.requires_grad}
assert all(x.grad is not None and x.grad.isfinite().all() for x in expected.values())
tensors = {'rgb24': torch.tensor(list(resized.tobytes()), dtype=torch.uint8).reshape(24, 24, 3), 'input_ids': ids.cpu(), 'labels': labels.cpu(), 'logits': out.logits.detach().cpu(), 'loss': out.loss.detach().cpu()}
tensors.update({k: v.cpu() for k, v in kwargs.items()})
for name, param in expected.items():
    tensors['grad.' + name] = param.grad.detach().cpu().contiguous()
save_file(tensors, str(work / 'image-answer-cuda.safetensors'))
before = {n: expected[n].detach().clone() for n in selected}
opt = torch.optim.AdamW(expected.values(), lr=0.001, weight_decay=0.0)
opt.step()
print(f'HF image answer={row["answer"]}, predicted target id={answer_ids[0]}, supervised targets=1, visual tokens={rows}, loss={out.loss.item():.8f}, finite named gradients={len(expected)}')
for n in selected:
    changed = torch.count_nonzero(before[n] != expected[n]).item()
    print(f'{n}: grad_norm={expected[n].grad.float().norm().item():.8g} changed_elements={changed}')
    assert changed > 0
