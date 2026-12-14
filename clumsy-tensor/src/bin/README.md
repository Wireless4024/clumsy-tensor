# Experiments

Cargo automatically discovers each `src/bin/<name>.rs` (with `fn main()`) and
`src/bin/<name>/main.rs`. No `[[bin]]` entry is needed for an ordinary experiment.
Keep helper modules inside the experiment's directory rather than adding another
top-level `.rs` file without a main function.

```sh
cargo run -p clumsy-tensor --bin tensor_api
cargo run -p clumsy-tensor --release --bin tensor_api
cargo run -p clumsy-tensor --bin check_binary_cuda --features cuda -- target/binary-foundation/sm_89/binary.cubin
```

`tensor_api` is auto-discovered. It runs on the CPU unless its first argument is
another device selector, such as `cuda:0`, which needs that backend's Cargo
feature. The CUDA checker has one explicit
manifest entry solely for `required-features = ["cuda"]`. Experiments needing an
optional dependency must enable its feature; add a required-features entry when
the experiment must be skipped by ordinary CPU-only builds.

Use `fn main() -> clumsy_tensor::Result<()>` and `?` to propagate Tensor
errors. Set `RUST_LIB_BACKTRACE=1` before launching to capture error backtraces;
`RUST_BACKTRACE=1` also enables panic backtraces. `{:?}` prints the error chain and
captured backtrace, while `{:#}` prints the chain without the trace. Release builds
benefit from `CARGO_PROFILE_RELEASE_DEBUG=1` for source locations.

References: <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#target-auto-discovery>
and <https://docs.rs/anyhow/1.0.104/anyhow/struct.Error.html>.
