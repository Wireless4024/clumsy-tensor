# Clumsy / GGML CUDA kernel benchmark

`clumsy-ggml` is an unpublished benchmark, not a GGML backend. It registers
an upstream PTX module alongside Clumsy's built-in `ggml` module and launches
both on CUDA device 0. No GGML shared library is linked. The runnable case is
**F32 → Q8_1 vector activation packing**, not the MMVQ or MMQ multiply.

### Build reference PTX

Use a local llama.cpp checkout at `b12556`
(`50518b64c6f2191a116d2760042f106c4b3387d7`). From the Clumsy repository
root, build only the upstream CUDA translation unit with its own Release
defines and flags. The commands below use GNU Make, CUDA's `cuobjdump`, and
SM89; choose a matching Clumsy device target when changing architecture.

```sh
src=/absolute/path/to/llama.cpp
out="$PWD/target/ggml-reference/b12556-sm89"
cmake -S "$src" -B "$out/build" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
make -C "$out/build/ggml/src/ggml-cuda" -j1 quantize.cu.o
obj="$out/build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/quantize.cu.o"
mkdir -p "$out/ptx"
(cd "$out/ptx" && cuobjdump -xptx all "$obj")
export GGML_BENCH_PTX="$out/ptx/quantize.cu.1.sm_89.ptx"
sha256sum "$GGML_BENCH_PTX"
cargo run --release --locked -p clumsy-ggml --features cuda
```

Supply only trusted PTX implementing the pinned kernel's semantics and native
signature. The build embeds that exact PTX and derives its parameter table;
the runner refuses to time a missing entry or mismatched output. Keep upstream
source, generated images and results out of version control.

### Read the result

`PACK_PARITY` compares every output byte, including K padding, for 64 rows of
4,064 F32 values. After parity passes, the runner warms up with 32 untimed
Clumsy launches followed by 32 untimed upstream launches on the same stream.
It waits for warmup to finish, then measures five ABBA rounds. Each `PACK_ABBA`
line reports four intervals (Clumsy, upstream, upstream, Clumsy) in
microseconds per launch, with 32 launches per interval. The ratio divides
the sum of both Clumsy intervals by the sum of both upstream intervals in
that round. `PACK_SUMMARY` gives the median and min–max range of the five ratios.
Allocation, module loading, parity, readback and warmup are outside timing.
The stream intervals can include submission gaps
and contention; report GPU activity, upstream revision, toolkit and target
alongside results. A packer ratio is not a matrix multiplication speedup.
