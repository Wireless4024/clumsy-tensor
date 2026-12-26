# SmolLM3 manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## SmolLM3 reference boundaries

Compare the actual cached/batched execution schedule with its matching HF
reference. Full-prefix logits alone do not establish cached-decode parity.
External native images must include the selected vendor-math operations;
CUDA model qualification uses `cublaslt`. Follow the cases and tolerances in
[`tests/smollm3.rs`](../../tests/smollm3.rs) and its fixture owners.

The full SmolLM3-3B HIP comparison remains unresolved. Tiny models and passing
operator comparisons do not qualify that checkpoint. Preserve this distinction
when reporting a supported loader, training smoke or native replay measurement.

For the [one-step BF16 training check on Vulkan](../../../docs/src/backends/wgpu.md#one-bf16-smollm3-step),
use the generated CUDA answers for the tiny model. The [training test](../../tests/smollm3_training.rs)
compares the supervised gradients and AdamW update separately from the overfit and resume test.

## SmolLM3 MLP component export

The [fixture entrypoint](../../tests/fixture.py) invokes
[`fixture_generators/smollm3_mlp.py`](../../tests/fixture_generators/smollm3_mlp.py)
during tiny fixture generation. Generated MLP files live under
`tests/fixtures/generated/smollm3/mlp/`, including the graph recipe, typed recipe,
Rust source and independent HF inputs/outputs. Completed fixture setup is reused;
it is not an unconditional source-regeneration command.

The CPU [exporter checks](../../tools/test-export-smollm3-mlp.py) construct tiny HF
modules directly, compare the tracked recipe and formatted Rust source, and
exercise graph-edge emission and rejection of unsupported modules. Run them
with the reference Python environment and the workspace's `rustfmt` toolchain:

```sh
"${CLUMSY_TEST_PYTHON:-.venv-test-references/bin/python}" \
  clumsy-transformer/tools/test-export-smollm3-mlp.py
```

Changes to the checked-in [`Mlp`](../../src/gated_mlp.rs) belong in the
generator. Run the generator with explicit model/output arguments in a fresh
task-owned directory, review its generated source and matching reference results,
and update the checked-in source deliberately. Its argument parser and the
fixture entrypoint own the current invocation; avoid a second copied export
command.

The checked-in source comes from the installed Transformers **5.20.1**
`SmolLM3MLP`; see [provenance and license](../../THIRD_PARTY_NOTICES.md#generated-smollm3-mlp).
The exporter traces the actual module with PyTorch FX. The graph recipe and
generated Rust follow the same five operations: gate projection, SiLU, up
projection, multiplication and down projection. The generator checks each
bias-free projection against explicit hidden and intermediate dimensions;
equal sizes do not tell it which dimension to use. Unsupported operations,
biased projections and GELU are rejected. Both exported recipes select native
SiLU explicitly; the checkpoint's `silu` selects the build default.

### Check the component and the decoder separately

Use the [tiny local fixture](../../../docs/src/models/transformers.md#run-a-local-numerical-model).
The generator records layer 0 inputs and outputs for prefixes of 1, 3 and 6
tokens. It requires bit-identical HF CPU replay on the saved F32 inputs.
That is a check on the reference data, not the Rust tolerance.

Select one name at a time from [`tests/smollm3.rs`](../../tests/smollm3.rs):

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test smollm3 \
  typed_and_graph_mlp_archives_match_same_input_hf_cpu_references -- --ignored --exact
```

- `typed_and_graph_mlp_archives_match_same_input_hf_cpu_references` explicitly
  casts the three projection weights to F32. It compares the direct module,
  registered typed recipe and graph on the same saved inputs, including JSON
  loading and native safetensors round trips for both recipes. Each output must
  be finite and within `3e-5 + 3e-5 * abs(reference)`.
- `mlp_recipes_use_the_model_prefill_and_cache_path` checks
  [MLP substitution](../../../docs/src/models/modules.md#substituting-a-smollm3-mlp)
  in the tiny **BF16** model. The checkpoint-configured typed recipe and the
  imported graph use the same decoder for fresh prefixes, cached chunks and
  reset. Even on CPU this test needs `reference-bf16-cuda.json` with matching
  schedules. [Prepare those answers on CUDA](../../../docs/src/development/testing.md#generated-binary-fixtures);
  the CPU fixture alone does not include them.
- `checkpoint_activation_selects_the_executed_mlp` checks that the `swish`
  alias preserves logits and `relu` changes them on the same checkpoint.

These checks cover an evaluation component, not training export, whole-model
export, a pretrained 3B checkpoint or native GPU execution.
