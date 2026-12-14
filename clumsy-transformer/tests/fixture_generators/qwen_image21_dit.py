"""Seeded velocity/intermediate references from the actual pinned Diffusers DiT.

No pretrained weights or mirrored forward implementation. Install Diffusers from
DIFFUSERS_REVISION; ordinary save/load supplies the checkpoint consumed by Rust.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
from unittest.mock import patch

import diffusers
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers import transformer_qwenimage21 as upstream
from safetensors.torch import load_file, save_file
import torch

DIFFUSERS_REVISION = "d9586a3dc62cce5091bdb7cff981d725f4a6dfe5"
RECIPE = 1


def verify_installation():
    provenance = importlib.metadata.distribution("diffusers").read_text("direct_url.json")
    data = json.loads(provenance or "{}")
    if DIFFUSERS_REVISION not in data.get("url", "") and (
            data.get("vcs_info", {}).get("commit_id") != DIFFUSERS_REVISION):
        raise RuntimeError(f"install Diffusers from revision {DIFFUSERS_REVISION}")


def create_checkpoint(directory):
    for backend in ("cpu", "cuda"):
        (directory / f"reference-bf16-{backend}.json").unlink(missing_ok=True)
    torch.manual_seed(456)
    model = QwenImage21Transformer2DModel(
        in_channels=64, out_channels=64, num_layers=2,
        attention_head_dim=128, num_attention_heads=2, context_in_dim=64,
        axes_dims_rope=(16, 56, 56), mlp_ratio=3, eps=1e-6, causal_condition=True)
    with torch.no_grad():
        model.txt_in.text_norm.weight.copy_(torch.linspace(-0.12, 0.18, 64))
        for name, parameter in model.named_parameters():
            if name.endswith(("norm_q.weight", "norm_k.weight")):
                parameter.add_(torch.linspace(-0.15, 0.19, parameter.numel()))
            # Only parameters are BF16. Nonpersistent time frequencies retain
            # their constructor precision (upstream issue #14935).
            parameter.data = parameter.data.to(torch.bfloat16)
    assert model.time_text_embed.time_proj.freqs.dtype == torch.float32
    model.save_pretrained(directory / "transformer", safe_serialization=True)
    (directory / "fixture.json").write_text(json.dumps({"recipe": RECIPE}) + "\n")


def reference(directory, device):
    model, loading = QwenImage21Transformer2DModel.from_pretrained(
        directory / "transformer", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incomplete fixture load: {loading}")
    if model.time_text_embed.time_proj.freqs.dtype != torch.float32:
        raise RuntimeError("loader rounded the nonpersistent time-frequency buffer")
    model = model.to(device=device).eval()
    expected_device = torch.device(device)
    tensors, trace, cases, handles = {}, {}, [], []
    attention_ops = set()

    def save(name, value, batch=True):
        if value.device != expected_device:
            raise RuntimeError(f"{name} ran on {value.device}, expected {expected_device}")
        if batch:
            assert value.shape[0] == 1, (name, value.shape)
            value = value[0]
        trace[name] = value.detach().cpu().contiguous().clone()

    names = {"img_in", "txt_in.text_norm", "txt_in.in_layer", "txt_in.act", "txt_in.out_layer",
             "time_text_embed.time_proj", "time_text_embed.timestep_embedder.linear_1",
             "time_text_embed.timestep_embedder.act", "time_text_embed.timestep_embedder.linear_2",
             "modulation.1", "norm_out.linear", "norm_out.norm", "norm_out", "proj_out"}
    for i in range(model.config.num_layers):
        prefix = f"transformer_blocks.{i}"
        names.add(prefix)
        names.update(f"{prefix}.{suffix}" for suffix in (
            "img_norm1", "img_norm2", "attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q",
            "attn.norm_k", "attn.to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"))
    for name, module in model.named_modules():
        if name in names:
            batch = not name.startswith(("time_text_embed.", "modulation.")) and name != "norm_out.linear"
            handles.append(module.register_forward_hook(
                lambda m, a, out, name=name, batch=batch: save(name, out, batch)))
        if name == "pos_embed":
            def position_hook(m, a, out):
                save("rotary.cos", out.real.unsqueeze(1), False)
                save("rotary.sin", out.imag.unsqueeze(1), False)
            handles.append(module.register_forward_hook(position_hook))
        if name == "transformer_blocks.0.img_norm1":
            handles.append(module.register_forward_pre_hook(lambda m, a: save("joint_input", a[0])))
        if name.endswith(".img_norm2"):
            prefix = name.removesuffix(".img_norm2")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.attention_residual", a[0])))
        if name.endswith(".attn.to_q"):
            prefix = name.removesuffix(".attn.to_q")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.modulated1", a[0])))
        if name.endswith(".img_mlp.proj"):
            prefix = name.removesuffix(".img_mlp.proj")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.modulated2", a[0])))
        if name.endswith(".attn.to_out.0"):
            prefix = name.removesuffix(".to_out.0")
            handles.append(module.register_forward_pre_hook(
                lambda m, a, prefix=prefix: save(f"{prefix}.attention", a[0].unflatten(-1, (2, 128)))))

    original_rotary = upstream.apply_rotary_emb_qwen
    rotary_index = 0

    def rotary(*args, **kwargs):
        nonlocal rotary_index
        result = original_rotary(*args, **kwargs)
        name = f"transformer_blocks.{rotary_index // 2}.attn.rotary_{'q' if rotary_index % 2 == 0 else 'k'}"
        save(name, result)
        rotary_index += 1
        return result

    with torch.inference_mode(), patch.object(upstream, "apply_rotary_emb_qwen", rotary):
        for name, text, height, width, timestep in (
                ("rect2x4", 3, 2, 4, 0.73), ("rect4x2", 9, 4, 2, 0.0), ("wide8x10", 5, 8, 10, 0.5)):
            generator = torch.Generator(device="cpu").manual_seed(801 + text)
            latents = torch.randn(64, height, width, generator=generator).to(torch.bfloat16).to(device)
            conditioning = torch.randn(text, 64, generator=generator).to(torch.bfloat16).to(device)
            packed = latents.permute(1, 2, 0).reshape(1, height * width, 64).contiguous()
            image_mask = torch.tensor([[False] * text + [True] * (height * width // 4)], device=device)
            trace.clear()
            rotary_index = 0
            save("latents", latents, False)
            save("conditioning", conditioning, False)
            save("packed_latents", packed)
            # Preserve ordinary upstream dispatch, including its explicit
            # boolean text mask. Record the ATen operators actually selected.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                output = model(hidden_states=packed, encoder_hidden_states=conditioning.unsqueeze(0),
                               timestep=torch.tensor([timestep], device=device), img_mask=image_mask,
                               img_shapes=[[(1, height, width)]], return_dict=False)[0]
            attention_ops.update(event.key for event in profile.key_averages()
                                 if event.key.startswith("aten::_scaled_dot_product_"))
            assert output.shape == (1, text + height * width, 64)
            assert rotary_index == 2 * model.config.num_layers
            velocity = output[0, text:].reshape(height, width, 64).permute(2, 0, 1).contiguous()
            save("velocity", velocity, False)
            for key, value in trace.items():
                tensors[f"{name}.{key}"] = value
            cases.append({"name": name, "timestep": timestep, "trace": list(trace)})
            print(f"IMAGE21_DIT_REFERENCE {name} device={device} trace={len(trace)}", flush=True)
    for handle in handles:
        handle.remove()
    backend = "cuda" if device.startswith("cuda") else "cpu"
    tensor_file = f"reference-bf16-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    metadata = {"recipe": RECIPE, "torch": torch.__version__, "diffusers": diffusers.__version__,
                "diffusers_revision": DIFFUSERS_REVISION, "device": str(expected_device),
                "attention": "PyTorch native SDPA / upstream boolean text mask",
                "attention_ops": sorted(attention_ops),
                "time_frequency_dtype": str(model.time_text_embed.time_proj.freqs.dtype),
                "tensor_file": tensor_file, "cases": cases}
    (directory / f"reference-bf16-{backend}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def fixed_velocity_backward(component, output_file):
    """Unmodified donor backward, before any update on the fixed flow example."""
    config = json.loads((component / "config.json").read_text())
    model = QwenImage21Transformer2DModel.from_config(config)
    # Assign the physical checkpoint parameters; do not round constructor buffers.
    # Match component_source's precedence; never substitute a different single
    # file when the native loader would select a sharded checkpoint.
    for filename in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        if (component / (filename + ".index.json")).exists():
            raise ValueError("the fixed-flow gradient fixture requires an unsharded BF16 checkpoint")
        weights = component / filename
        if weights.exists():
            break
    else:
        raise FileNotFoundError(f"no dense safetensors checkpoint in {component}")
    state = load_file(weights)
    assert all(t.dtype == torch.bfloat16 for t in state.values())
    model.load_state_dict(state, strict=True, assign=True)
    model.to("cuda").eval()
    assert model.time_text_embed.time_proj.freqs.dtype == torch.float32
    channels, width = config["in_channels"], config["context_in_dim"]
    i = torch.arange(channels * 4, device="cuda").reshape(channels, 2, 2)
    clean = ((i % 31).float() - 15) / 16
    noise = (((17 * i + 9) % 37).float() - 18) / 16
    latent = ((noise + clean) * 0.5).bfloat16()
    target = noise - clean
    text = (((torch.arange(3 * width, device="cuda") % 29).float() - 14) / 16).reshape(3, width).bfloat16()
    output = model(hidden_states=latent.permute(1, 2, 0).reshape(1, 4, channels).contiguous(),
                   encoder_hidden_states=text.unsqueeze(0), timestep=torch.tensor([0.5], device="cuda"),
                   img_mask=torch.tensor([[False, False, False, True]], device="cuda"),
                   img_shapes=[[(1, 2, 2)]], return_dict=False)[0]
    velocity = output[0, 3:].reshape(2, 2, channels).permute(2, 0, 1).contiguous()
    loss = (velocity.float() - target).square().mean()
    loss.backward()
    tensors = dict(latent=latent, text=text, target=target, velocity=velocity, loss=loss)
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.dtype == torch.bfloat16 and p.grad.isfinite().all(), name
        tensors[f"grad.{name}"] = p.grad
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(output_file),
              metadata={"diffusers_revision": DIFFUSERS_REVISION, "torch": str(torch.__version__), "backend": "cuda"})
    print(f"Diffusers CUDA velocity MSE={loss.item():.9f}; gradients={len(tensors)-5}; output={output_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gradient-output", type=Path,
                        help="differentiate a dense component directory on the fixed CUDA flow example")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    if args.gradient_output:
        if args.create or args.device != "cuda":
            parser.error("--gradient-output requires an existing component and --device cuda")
        fixed_velocity_backward(args.directory, args.gradient_output)
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.create:
        create_checkpoint(args.directory)
    reference(args.directory, args.device)


if __name__ == "__main__":
    main()
