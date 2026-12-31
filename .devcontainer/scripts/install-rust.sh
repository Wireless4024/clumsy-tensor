#!/usr/bin/env bash
set -euo pipefail

variant="${1:?expected image variant}"
toolchain_file="${2:?expected rust-toolchain.toml}"
toolchain="$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["toolchain"]["channel"])' "$toolchain_file")"
if [[ "$(id -un)" != ubuntu ]]; then
    echo "Install Rust as ubuntu so the toolchain stays writable." >&2
    exit 1
fi

installer="$(mktemp)"
trap 'rm -f "$installer"' EXIT
curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "$installer"
sh "$installer" -y --no-modify-path --profile minimal --default-toolchain "$toolchain" \
    --component rust-src --component rust-analyzer --component clippy --component rustfmt --component llvm-tools
if [[ "$variant" != cpu ]]; then
    rustup component add --toolchain "$toolchain" llvm-bitcode-linker
fi
if [[ "$variant" == nvidia || "$variant" == full ]]; then
    rustup target add --toolchain "$toolchain" nvptx64-nvidia-cuda
    ptxas --version
    test -r /usr/local/cuda/nvvm/libdevice/libdevice.10.bc
fi
if [[ "$variant" == amdgpu || "$variant" == full ]]; then
    # AMDGCN builds rebuild core/alloc; there is no prebuilt std target to install.
    rustc "+$toolchain" -vV | rg '^LLVM version: 23\.'
fi
if [[ "$variant" == full ]]; then
    /opt/rocm/bin/hipcc --version
fi
rustc "+$toolchain" -vV
cargo "+$toolchain" --version
cargo "+$toolchain" fmt --version
cargo "+$toolchain" clippy --version
