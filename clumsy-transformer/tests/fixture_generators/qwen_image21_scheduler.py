"""Pinned original Image 2.1 schedules, Euler updates and seeded denoising.

Calls the actual Diffusers scheduler and transformer. The unchanged pipeline
helpers are extracted from that installation; no scheduler math is mirrored.
Only original checkpoint metadata/licenses are downloaded, never model weights.
"""
import argparse
import ast
import inspect
import json
from pathlib import Path
import urllib.request

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
import numpy as np
from safetensors.torch import save_file
import torch

from qwen_image21_dit import DIFFUSERS_REVISION, verify_installation

MODEL_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
RECIPE = 1


def metadata(directory):
    upstream = directory / "upstream"
    scheduler_directory = directory / "scheduler"
    upstream.mkdir(exist_ok=True)
    scheduler_directory.mkdir(exist_ok=True)
    base = f"https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/{MODEL_REVISION}"
    for path, url in (
            (scheduler_directory / "scheduler_config.json", f"{base}/scheduler/scheduler_config.json"),
            (upstream / "model_index.json", f"{base}/model_index.json"),
            (upstream / "QWEN-RESEARCH-LICENSE", f"{base}/LICENSE"),
            (upstream / "DIFFUSERS-LICENSE", f"https://raw.githubusercontent.com/huggingface/diffusers/{DIFFUSERS_REVISION}/LICENSE")):
        if not path.is_file():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
    if json.loads((upstream / "model_index.json").read_text()).get("sample_sigmas") is not None:
        raise RuntimeError("original profile must use the pipeline's uniform sigma grid")
    return json.loads((scheduler_directory / "scheduler_config.json").read_text())


def pipeline_helpers():
    path = Path(diffusers.__file__).parent / "pipelines/qwenimage21/pipeline_qwenimage21.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {"calculate_shift", "retrieve_timesteps"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == names
    namespace = {"torch": torch, "inspect": inspect}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["calculate_shift"], namespace["retrieve_timesteps"]


def make_schedule(config, helpers, height, width, steps, device):
    calculate_shift, retrieve_timesteps = helpers
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
    mu = calculate_shift(height * width, config["base_image_seq_len"], config["max_image_seq_len"],
                         config["base_shift"], config["max_shift"])
    # Pipeline default when both caller sigmas and sample_sigmas are absent.
    sigmas = np.linspace(1.0, 1 / steps, steps)
    timesteps, actual_steps = retrieve_timesteps(scheduler, steps, device, sigmas=sigmas, mu=mu)
    assert actual_steps == steps
    scheduler.set_begin_index(0)
    return scheduler, timesteps, mu


def reference(directory, dit_directory, device):
    if json.loads((dit_directory / "fixture.json").read_text()).get("recipe") != 1:
        raise RuntimeError("prepare the seeded qwen-image21-dit recipe first")
    config = metadata(directory)
    helpers = pipeline_helpers()
    expected_device = torch.device(device)
    tensors, schedules, updates = {}, [], []

    def save(name, value):
        assert value.device == expected_device, (name, value.device, expected_device)
        tensors[name] = value.detach().cpu().contiguous().clone()

    with torch.inference_mode():
        for height, width, steps in ((16, 16, 40), (64, 64, 40), (64, 128, 40),
                                     (128, 128, 40), (2, 4, 40), (16, 16, 2), (32, 64, 7)):
            name = f"n{height * width}_k{steps}"
            scheduler, timesteps, mu = make_schedule(config, helpers, height, width, steps, device)
            model_times = torch.stack([t.expand(1).to(torch.bfloat16) / 1000 for t in timesteps])
            schedules.append({"name": name, "height": height, "width": width, "steps": steps, "mu": mu,
                              "sigmas": scheduler.sigmas.cpu().tolist(), "timesteps": timesteps.cpu().tolist(),
                              "model_timesteps": model_times.float().flatten().cpu().tolist()})
            for label, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
                scheduler, timesteps, _ = make_schedule(config, helpers, height, width, steps, device)
                generator = torch.Generator(device="cpu").manual_seed(1979 + height * width + steps)
                # Small operator samples isolate arithmetic from schedule geometry.
                sample = torch.randn(3, 17, generator=generator).to(dtype).to(device)
                velocities = (torch.randn(steps, 3, 17, generator=generator) * 0.7).to(dtype).to(device)
                samples = [sample]
                for index, time in enumerate(timesteps):
                    sample = scheduler.step(velocities[index], time, sample, return_dict=False)[0]
                    assert sample.dtype == dtype
                    samples.append(sample)
                update_name = f"{name}.{label}"
                save(f"{update_name}.velocities", velocities)
                save(f"{update_name}.samples", torch.stack(samples))
                updates.append({"name": update_name, "schedule": name, "dtype": label})
            print(f"IMAGE21_SCHEDULE_REFERENCE {name} device={device} mu={mu:.15g}", flush=True)

        # Reuse the previous chunk's locally seeded checkpoint, with its actual
        # loader and F32 nonpersistent time frequencies. No blanket BF16 cast.
        model, loading = QwenImage21Transformer2DModel.from_pretrained(
            dit_directory / "transformer", torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False, local_files_only=True, output_loading_info=True)
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"incomplete fixture load: {loading}")
        assert model.time_text_embed.time_proj.freqs.dtype == torch.float32
        model = model.to(device=device).eval()
        generator = torch.Generator(device="cpu").manual_seed(804)
        latents = torch.randn(64, 2, 4, generator=generator).to(torch.bfloat16).to(device)
        text = torch.randn(3, 64, generator=generator).to(torch.bfloat16).to(device)
        image_mask = torch.tensor([[False] * 3 + [True] * 2], device=device)
        sample = latents.permute(1, 2, 0).reshape(1, 8, 64).contiguous()
        scheduler, timesteps, _ = make_schedule(config, helpers, 2, 4, 40, device)
        samples, velocities, attention_ops = [latents], [], set()

        def predict(time):
            # The actual no-CFG pipeline's timestep, masks, model call and slice.
            model_time = time.expand(sample.shape[0]).to(sample.dtype) / 1000
            output = model(hidden_states=sample, encoder_hidden_states=text.unsqueeze(0),
                           timestep=model_time, img_mask=image_mask,
                           img_shapes=[[(1, 2, 4)]], return_dict=False)[0]
            assert output.shape == (1, 11, 64)
            return output[:, -sample.size(1):]

        for index, time in enumerate(timesteps):
            if index == 0:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                    velocity = predict(time)
                attention_ops.update(event.key for event in profile.key_averages()
                                     if event.key.startswith("aten::_scaled_dot_product_"))
            else:
                velocity = predict(time)
            sample = scheduler.step(velocity, time, sample, return_dict=False)[0]
            velocities.append(velocity[0].reshape(2, 4, 64).permute(2, 0, 1))
            samples.append(sample[0].reshape(2, 4, 64).permute(2, 0, 1))
        save("denoising.conditioning", text)
        save("denoising.velocities", torch.stack(velocities))
        save("denoising.samples", torch.stack(samples))
        print(f"IMAGE21_DENOISING_REFERENCE steps=40 device={device} shape={list(samples[-1].shape)}", flush=True)

    backend = "cuda" if expected_device.type == "cuda" else "cpu"
    tensor_file = f"reference-{backend}.safetensors"
    save_file(tensors, str(directory / tensor_file))
    record = {"recipe": RECIPE, "torch": torch.__version__, "numpy": np.__version__,
              "diffusers": diffusers.__version__, "diffusers_revision": DIFFUSERS_REVISION,
              "model_revision": MODEL_REVISION, "device": str(expected_device),
              "gpu": torch.cuda.get_device_name(expected_device) if backend == "cuda" else None,
              "tensor_file": tensor_file, "schedules": schedules, "updates": updates,
              "denoising": {"schedule": "n8_k40", "steps": 40, "height": 2, "width": 4, "text_tokens": 3,
                            "dit_recipe": 1, "use_kv_cache": False, "true_cfg_scale": 1.0,
                            "attention_ops": sorted(attention_ops),
                            "time_frequency_dtype": str(model.time_text_embed.time_proj.freqs.dtype)}}
    (directory / f"reference-{backend}.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dit-directory", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify_installation()
    torch.set_num_threads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    reference(args.directory, args.dit_directory, args.device)


if __name__ == "__main__":
    main()
