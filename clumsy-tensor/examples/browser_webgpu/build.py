"""Build the static Tensor worker site with the reference-fixture Python."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / "target"
OUT = TARGET / "browser-example"
SITE = OUT / "site"
STORE = OUT / "shaders"

# Include both operation checks and the seeded model, not all of native WGPU.
EXPORTS = {
    "data": """
        fill_u32 fill_u64 copy_u16 copy_u16_inline copy_u32 copy_u32_inline
        copy_u64 copy_u64_inline cast_bf16_f32 cast_f32_bf16
    """,
    "unary": """
        silu_f32_contiguous silu_f32_strided silu_f32_backward
        sqr_f32_contiguous sqr_f32_strided sqr_f32_backward
        sqr_bf16_contiguous sqr_bf16_strided sqr_bf16_backward_f32
        umul_f32_contiguous umul_f32_strided umul_f32_backward
        udiv_f32_contiguous udiv_f32_strided udiv_f32_backward
        neg_f32_contiguous neg_f32_strided neg_f32_backward
    """,
    "binary": """
        add_f32_contiguous add_f32_inline_grid_stride1
        sub_f32_contiguous sub_f32_inline_grid_stride1
        mul_f32_contiguous mul_f32_inline_grid_stride1
        div_f32_contiguous div_f32_inline_grid_stride1
        add_assign_f32_contiguous add_assign_f32_inline_strided
        add_assign_f32_strided add_assign_f32_transpose
        mul_backward_f32_contiguous mul_backward_f32_inline_strided
        mul_backward_f32_strided mul_backward_f32_transpose
    """,
    "reduce": """
        sum_to_f32 sum_all_f32_inline softmax_subgroup_2_f32 softmax_subgroup_3_f32
        softmax_backward_f32 rmsnorm_f32 rmsnorm_f32_workgroup rmsnorm_stats_f32
        rmsnorm_backward_f32 norm_weight_backward_f32 class_validate_u32
        cross_entropy_u32_f32 cross_entropy_backward_u32_f32
    """,
    "nn": "matmul_f32_f32_inline",
    "indexing": "validate_indices_u32 index_select_u32_f32 index_backward_u32_f32 index_add_u32_f32",
}


def run(*command, **env):
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, **env})


def build_shaders():
    entries = {family: [f"clumsy_{name}" for name in names.split()] for family, names in EXPORTS.items()}
    run("cargo", "xtask", "spirv", "--locked", "--verify",
        "--target-dir", TARGET / "browser-spirv", "--store", STORE,
        *(f"--family-entry={family}={name}" for family, names in entries.items() for name in names))

    # --verify checks SPIR-V. Translation to WGSL is optional for the builder, not the browser.
    for family, names in entries.items():
        receipt = json.loads((STORE / f"{family}.portable-u32-f32.receipt.json").read_text())
        published = {row["entry"] for row in receipt["entries"] if row.get("wgsl_sha256")}
        missing = set(names) - published
        if missing:
            raise SystemExit(f"{family}: missing WGSL for {', '.join(sorted(missing))}")


def main():
    build_shaders()
    run("cargo", "build", "--locked", "-Zbuild-std=std,panic_abort", "--target", "wasm32-unknown-unknown",
        "--target-dir", TARGET, "-p", "clumsy-tensor", "--example", "browser_webgpu",
        "--no-default-features", "--features", "fast-cpu-compile,wgpu", CLUMSY_KERNEL_BUNDLE=str(STORE))
    run("wasm-bindgen", "--target", "web", "--no-typescript", "--remove-name-section", "--out-dir", SITE,
        TARGET / "wasm32-unknown-unknown/debug/examples/browser_webgpu.wasm")
    for source in ("browser_webgpu.html", "browser_webgpu_worker.js"):
        shutil.copyfile(ROOT / "clumsy-tensor/examples" / source, SITE / source)

    generator = ROOT / "clumsy-transformer/tests/fixture_generators/smollm3.py"
    run(sys.executable, generator, "--fixture", OUT / "seed")
    run(sys.executable, generator, "--browser-fixture", OUT / "seed", "--output", SITE / "smollm3.safetensors")
    print(f"Serve {SITE} and open /browser_webgpu.html")


if __name__ == "__main__":
    main()
