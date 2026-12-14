# Reference fixtures

From the workspace root, [install the Python prerequisites](../docs/src/development/testing.md#generated-binary-fixtures) once, then:

```sh
cargo xtask fixture
cargo test --locked -p clumsy-nn --no-default-features --test npy -- --ignored
```

NumPy writes the NPY v1/v3 inputs once into `tests/fixtures/generated/npy`.
Ordinary Cargo tests need no Python. The Rust tests never generate or download inputs.

## HF and GGUF weight names

Use a local llama.cpp checkout at `ab76459b0` and the CPU reference environment.
The recipe converts a synthetic F32 embedding, gated MLP, and four distinct attention
projection matrices per architecture; no model download or GPU is needed.

```sh
PIN=/path/to/llama.cpp
PYTHONPATH="$PIN:$PIN/gguf-py" .venv-test-references/bin/python clumsy-nn/tests/fixture.py gguf-names
cargo test --locked --release -p clumsy-nn --no-default-features --features ggml \
  --test gguf converter_weights_match_safetensors_by_hf_name -- --ignored --exact
```

## Optional full GGUF inventory

```sh
.venv-test-references/bin/python clumsy-nn/tests/fixture.py https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF
cargo test --locked --release -p clumsy-nn --no-default-features --features ggml --test gguf -- --ignored external_ --test-threads=1
```

Pass an existing directory containing both IQ2_S and IQ3_S files instead of the
URL to reuse it without copying. The recipe owns the model paths; no environment
variables or test-source edits are needed.

## Optional compressed-tensors reference

After installing the documented FP8 extras:

```sh
.venv-test-references/bin/python clumsy-nn/tests/fixture.py fp8
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-nn --no-default-features --test mxfp8_reference -- --ignored external_ --test-threads=1
```

Generation requires CUDA; consuming saved answers on CPU does not. Select the
appropriate Cargo feature, device and matching images for native qualification.
