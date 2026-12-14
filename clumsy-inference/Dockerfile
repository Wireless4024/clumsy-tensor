# syntax=docker/dockerfile:1
# Build from the workspace root. The CUDA kernel driver comes from the host.
FROM ubuntu:24.04 AS repositories
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
ADD --chmod=0644 --checksum=sha256:2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b https://repo.radeon.com/rocm/rocm.gpg.key /etc/apt/keyrings/rocm.asc
RUN echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/7.2.4 noble main' > /etc/apt/sources.list.d/rocm.list \
    && printf 'Package: *\nPin: origin repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm

FROM repositories AS build-sdk
ADD --chmod=0644 https://apt.llvm.org/llvm-snapshot.gpg.key /etc/apt/keyrings/llvm.asc
RUN echo 'deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-23 main' > /etc/apt/sources.list.d/llvm.list \
    && apt-get update && apt-get install -y --no-install-recommends \
       ca-certificates curl build-essential cmake pkg-config libssl-dev \
       clang-23 lld-23 llvm-23-dev libclang-23-dev libpolly-23-dev zlib1g-dev libzstd-dev \
       rocm-device-libs \
    && rm -rf /var/lib/apt/lists/*

FROM build-sdk AS builder
ENV TABLEGEN_230_PREFIX=/usr/lib/llvm-23 LIBCLANG_PATH=/usr/lib/llvm-23/lib LLVM_CONFIG=/usr/lib/llvm-23/bin/llvm-config \
    ROCM_HOME=/opt/rocm \
    PATH="/root/.cargo/bin:/usr/lib/llvm-23/bin:${PATH}" \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-Ctarget-cpu=x86-64-v3"
WORKDIR /src
COPY rust-toolchain.toml .
RUN curl -fsSLo /tmp/rustup-init.sh https://sh.rustup.rs \
    && sh /tmp/rustup-init.sh -y --no-modify-path --default-toolchain none \
    && rustup show active-toolchain && rm /tmp/rustup-init.sh
COPY . .
ARG CLUMSY_BUNDLE_SMS=89
ARG CLUMSY_BUNDLE_PTX=8.8
ARG CLUMSY_BUNDLE_GFX=gfx1201
ENV CLUMSY_CUDA_PORTABLE=1
RUN --mount=type=cache,target=/src/target \
    --mount=type=cache,target=/root/.cargo/registry \
    set -eu; \
    cargo build --locked -p xtask; \
    store=$(mktemp -d /tmp/inference-images.XXXXXX); \
    target/debug/xtask amdgpu --all-families --gfx "$CLUMSY_BUNDLE_GFX" --wave 32 --ggml --distribution --out-dir "$store" & hip=$!; \
    target/debug/xtask cuda --all-families --ggml --release --distribution --sm "$CLUMSY_BUNDLE_SMS" --ptx "$CLUMSY_BUNDLE_PTX" --out-dir "$store" & cuda=$!; \
    rc=0; wait "$hip" || rc=1; wait "$cuda" || rc=1; test "$rc" = 0; \
    sms=$(printf '%s' "$CLUMSY_BUNDLE_SMS" | sed -E 's/:[^,]*//g; s/sm_?//g'); \
    CLUMSY_BUNDLE_SMS="$sms" CLUMSY_KERNEL_BUNDLE="$store" cargo build --locked --release -p clumsy-inference --bin clumsy-inference --features cuda,hip,bundle,image-io; \
    install -s target/release/clumsy-inference /usr/local/bin/clumsy-inference; rm -r "$store"

FROM repositories AS hip-libs
# HIP opens COMGR dynamically, even when the kernels are prebuilt code objects.
RUN set -eu; apt-get update; apt-get install -y --no-install-recommends hip-runtime-amd; \
    mkdir -p /runtime/lib /runtime/share/doc; \
    for so in libamdhip64.so.7 libhsa-runtime64.so.1 librocprofiler-register.so.0 libamd_comgr.so.3; do \
        cp -L "/opt/rocm/lib/$so" /runtime/lib/; \
    done; \
    for pkg in hip hsa-rocr rocprofiler-register amd_comgr; do \
        cp -rL "/opt/rocm/share/doc/$pkg" /runtime/share/doc/; \
    done

# NVIDIA Container Toolkit supplies the host's libcuda rather than shipping
# a second driver in every image, including those deployed on AMD hosts.
FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://github.com/Wireless4024/clumsy-tensor" \
      org.opencontainers.image.description="Clumsy inference server for CUDA and HIP. The host supplies the NVIDIA driver. For embedded device-library terms see /usr/share/doc/clumsy-inference/licenses/."
COPY --from=hip-libs /runtime/ /opt/rocm/
RUN apt-get update && apt-get install -y --no-install-recommends \
       ca-certificates libdrm2 libdrm-amdgpu1 libelf1t64 libnuma1 \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig \
    && install -d -o 1000 -g 1000 /var/lib/clumsy
COPY --from=builder /usr/local/bin/clumsy-inference /usr/local/bin/
COPY LICENSE-* NOTICE.md clumsy-inference/LICENSE-AUDIO-DEPENDENCIES clumsy-inference/LICENSE-PILLOW clumsy-inference/LICENSE-TORCHAUDIO clumsy-inference/THIRD_PARTY_NOTICES.md /usr/share/doc/clumsy-inference/
# HIP links ROCm device code at build time in addition to its runtime libraries.
COPY --from=build-sdk /opt/rocm-7.2.4/share/doc/rocm-device-libs/LICENSE.TXT /usr/share/doc/clumsy-inference/licenses/rocm-device-libs.txt
ENV HOME=/var/lib/clumsy
USER 1000:1000
RUN clumsy-inference --help >/dev/null
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/clumsy-inference"]
CMD ["serve", "--listen", "0.0.0.0:8000"]
