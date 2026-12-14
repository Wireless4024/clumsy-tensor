"""Generate original BF16 paged-adjoint test data with ATen CUDA FlashAttention."""
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    device = "cuda:0"
    tokens, heads, kv_heads, dim = 3, 4, 2, 4
    q = torch.tensor([(i % 13 - 6) / 8 for i in range(tokens * heads * dim)], device=device, dtype=torch.bfloat16).reshape(tokens, heads, dim).requires_grad_()
    k = torch.tensor([(i % 11 - 5) / 8 for i in range(tokens * kv_heads * dim)], device=device, dtype=torch.bfloat16).reshape(tokens, kv_heads, dim).requires_grad_()
    v = torch.tensor([(i % 7 - 3) / 4 for i in range(tokens * kv_heads * dim)], device=device, dtype=torch.bfloat16).reshape(tokens, kv_heads, dim).requires_grad_()
    g = torch.tensor([(i % 5 - 2) / 7 for i in range(q.numel())], device=device, dtype=torch.bfloat16).reshape_as(q)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        output = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
            v.transpose(0, 1)[None], is_causal=True, enable_gqa=True, scale=0.5)[0].transpose(0, 1)
    output.backward(g)
    result = {"torch": torch.__version__, "revision": torch.version.git_version, "device": device,
              "backend": "SDPBackend.FLASH_ATTENTION", "shape": [tokens, heads, kv_heads, dim], "scale": 0.5}
    result.update({name: value.detach().float().flatten().tolist() for name, value in
                   {"q": q, "k": k, "v": v, "seed": g, "output": output, "dq": q.grad, "dk": k.grad, "dv": v.grad}.items()})
    for value in (q, k, v):
        value.grad = None
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        first = torch.nn.functional.scaled_dot_product_attention(q[:2].transpose(0, 1)[None], k[:2].transpose(0, 1)[None],
            v[:2].transpose(0, 1)[None], is_causal=True, enable_gqa=True, scale=0.5)[0].transpose(0, 1)
        last = torch.nn.functional.scaled_dot_product_attention(q[2:].transpose(0, 1)[None], k.transpose(0, 1)[None],
            v.transpose(0, 1)[None], is_causal=False, enable_gqa=True, scale=0.5)[0].transpose(0, 1)
        chunked = torch.cat((first, last))
    chunked.backward(g)
    result["chunked"] = {name: value.detach().float().flatten().tolist() for name, value in
                         {"output": chunked, "dq": q.grad, "dk": k.grad, "dv": v.grad}.items()}
    path = Path(__file__).parent / "fixtures" / "paged_backward.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {path}: {result['torch']} {result['device']} {result['backend']}")


if __name__ == "__main__":
    main()
