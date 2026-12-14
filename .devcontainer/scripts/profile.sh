# Shared login environment, including SSH's fresh sessions.
export CARGO_HOME=/home/ubuntu/.cargo
export RUSTUP_HOME=/home/ubuntu/.rustup
# SSH starts a fresh environment; keep an explicit per-session override if set.
export CARGO_PROFILE_RELEASE_INCREMENTAL="${CARGO_PROFILE_RELEASE_INCREMENTAL:-true}"
export PATH="/home/ubuntu/.cargo/bin:$PATH"
if [ -x /opt/clumsy-test-references/bin/python ]; then
    export CLUMSY_TEST_PYTHON="${CLUMSY_TEST_PYTHON:-/opt/clumsy-test-references/bin/python}"
fi
if [ -d /usr/lib/llvm-23 ]; then
    export TABLEGEN_230_PREFIX=/usr/lib/llvm-23
    export LIBCLANG_PATH=/usr/lib/llvm-23/lib
    export LLVM_CONFIG=/usr/lib/llvm-23/bin/llvm-config
    export PATH="/usr/lib/llvm-23/bin:$PATH"
fi
if [ -d /opt/rocm ]; then
    export ROCM_PATH=/opt/rocm
    export HIP_PATH=/opt/rocm
    export PATH="$PATH:/opt/rocm/bin"
fi
if [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH="$PATH:/usr/local/cuda/bin"
fi
