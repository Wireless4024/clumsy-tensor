"""One BF16 still-image conditioning loss against stock HF CUDA, without pretrained downloads."""
import argparse
from pathlib import Path

from PIL import Image
from safetensors.torch import save_file
import torch
from transformers import Qwen2VLImageProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, help='new fixture directory')
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=False)
checkpoint = root / 'checkpoint'
torch.manual_seed(832)
torch.set_num_threads(1)
torch.backends.cuda.matmul.fp32_precision = 'ieee'
config = Qwen3VLConfig(
    text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
                     pad_token_id=0, rope_parameters=dict(rope_type='default', rope_theta=5000000.,
                     mrope_section=[2, 1, 1], mrope_interleaved=True)),
    vision_config=dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
                       num_position_embeddings=16, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
                       deepstack_visual_indexes=[0]), image_token_id=30, video_token_id=31,
    vision_start_token_id=28, vision_end_token_id=29, tie_word_embeddings=False)
Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(checkpoint)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
processor = Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2, do_resize=False,
                                  image_mean=[0.5]*3, image_std=[0.5]*3)
processor.save_pretrained(checkpoint)
pixels = processor(images=Image.frombytes('RGB', (8, 8), bytes((i*7+3) % 251 for i in range(192))),
                   return_tensors='pt')
ids = torch.tensor([[1, 28, 30, 30, 30, 30, 29, 4, 5]], device='cuda')
# Clumsy returns the input to the wrapper's final RMSNorm, not its vocabulary logits.
rows = []
hook = model.model.language_model.norm.register_forward_pre_hook(lambda module, args: rows.append(args[0]))
output = model(input_ids=ids, pixel_values=pixels.pixel_values.cuda(), image_grid_thw=pixels.image_grid_thw.cuda(),
               mm_token_type_ids=ids.eq(config.image_token_id).long(), use_cache=False)
hook.remove()
hidden, = rows
loss = hidden[0, -1].float().square().mean()
loss.backward()
reference = {'hidden': hidden[0].detach().cpu(), 'loss': loss.detach().cpu(), 'logits': output.logits[0].detach().cpu()}
for name, weight in model.named_parameters():
    if weight.grad is not None:
        assert weight.grad.isfinite().all(), name
        reference['grad.' + name] = weight.grad.detach().cpu().contiguous()
save_file(reference, str(root / 'hf-hidden.safetensors'))
print(f'HF CUDA loss={loss.item():.10g}, conditioning gradients={len(reference)-3}')
