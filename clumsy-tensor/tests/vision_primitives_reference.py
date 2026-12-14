"""Small independent ATen CUDA answers for full attention and BF16 LayerNorm."""
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def values(tensor):
    return tensor.detach().float().flatten().tolist()


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    device = "cuda:0"
    cases = []
    for queries, keys, heads, kv_heads, dim in [(3, 7, 4, 2, 4), (17, 3, 2, 2, 8)]:
        q = torch.tensor([(i % 13 - 6) / 8 for i in range(queries * heads * dim)], device=device, dtype=torch.bfloat16).reshape(queries, heads, dim).requires_grad_()
        k = torch.tensor([(i % 11 - 5) / 8 for i in range(keys * kv_heads * dim)], device=device, dtype=torch.bfloat16).reshape(keys, kv_heads, dim).requires_grad_()
        v = torch.tensor([(i % 7 - 3) / 4 for i in range(keys * kv_heads * dim)], device=device, dtype=torch.bfloat16).reshape(keys, kv_heads, dim).requires_grad_()
        seed = torch.tensor([(i % 5 - 2) / 7 for i in range(q.numel())], device=device, dtype=torch.bfloat16).reshape_as(q)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            output = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], is_causal=False, enable_gqa=True, scale=0.5)[0].transpose(0, 1)
        output.backward(seed)
        case = {"shape": [queries, keys, heads, kv_heads, dim], "scale": 0.5}
        case.update({name: values(value) for name, value in {"q": q, "k": k, "v": v, "seed": seed, "output": output, "dq": q.grad, "dk": k.grad, "dv": v.grad}.items()})
        cases.append(case)
    norms = []
    for seed_dtype in (torch.bfloat16, torch.float32):
        x = torch.tensor([-.7, .11, .3, -.25, .53, .77, -.19, .27, .91, -.31, .43, .67], dtype=torch.bfloat16, device=device).reshape(4, 3).T.contiguous().float().requires_grad_()
        w = torch.tensor([.3, .6, -.9, .14], dtype=torch.bfloat16, device=device).float().requires_grad_()
        b = torch.tensor([.13, -.21, .04, .07], dtype=torch.bfloat16, device=device).float().requires_grad_()
        seed = torch.tensor([1.003, -.113, .777, .503, -2.007, .333, .117, -1.031, .931, .611, .713, -.917], device=device, dtype=seed_dtype).reshape(4, 3).T.contiguous()
        # The primitive's declared working-value contract is F32 affine LayerNorm,
        # with a BF16 stored result and independently selected leaf cotangents.
        output = torch.nn.functional.layer_norm(x, (4,), w, b, 1e-6)
        output.backward(seed.float())
        case = {"seed_dtype": str(seed_dtype)}
        case.update({name: values(value) for name, value in {"input": x, "weight": w, "bias": b, "seed": seed, "output": output.bfloat16(), "dx": x.grad, "dw": w.grad, "db": b.grad}.items()})
        norms.append(case)
    result = {"torch": torch.__version__, "revision": torch.version.git_version, "device": device, "attention_backend": "SDPBackend.FLASH_ATTENTION", "attention": cases, "layer_norm": norms}
    path = Path(__file__).parent / "fixtures" / "vision_primitives.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {path}: {result['torch']} {device}")


if __name__ == "__main__":
    main()
