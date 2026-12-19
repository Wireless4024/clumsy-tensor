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
# Plain SM targets use CLUMSY_BUNDLE_PTX. Keep the older driver path and
# select PTX 9.0 only for the targets whose names require it.
ARG CLUMSY_BUNDLE_SMS=75:ptx74,80:ptx74,86:ptx74,87:ptx74,88:ptx90,89,90,100,103,110:ptx90,120
ARG CLUMSY_BUNDLE_PTX=8.8
# HIP needs an exact processor match, including integrated wave32 GPUs.
ARG CLUMSY_BUNDLE_GFX=gfx1010,gfx1011,gfx1012,gfx1013,gfx1030,gfx1031,gfx1032,gfx1033,gfx1034,gfx1035,gfx1036,gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1152,gfx1153,gfx1154,gfx1170,gfx1171,gfx1172,gfx1200,gfx1201,gfx1250,gfx1251,gfx1310
# The executable reports the revision it was built from. The context carries no Git
# directory, so the release dry run passes the commit and its date; without them the
# executable reports an unknown revision. Only the host build reads these.
ARG CLUMSY_BUILD_REVISION=
ARG CLUMSY_BUILD_DATE=
# Both GPU builders and the host must compile with the same numerical policy.
ENV CLUMSY_CUDA_PORTABLE=1 CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast
# Each backend shares the builder's CPUs across targets, then packages its families.
# Keep host function names for panic backtraces without shipping debug sections.
RUN --mount=type=cache,target=/src/target \
    --mount=type=cache,target=/root/.cargo/registry \
    set -eu; \
    cargo build --release --locked -p xtask; \
    store=/opt/clumsy-kernels; mkdir "$store"; \
    target/release/xtask cuda --all-families --ggml --release --distribution --sm "$CLUMSY_BUNDLE_SMS" --ptx "$CLUMSY_BUNDLE_PTX" --out-dir "$store"; \
    target/release/xtask amdgpu --all-families --gfx "$CLUMSY_BUNDLE_GFX" --wave 32 --ggml --distribution --out-dir "$store"; \
    sms=$(printf '%s' "$CLUMSY_BUNDLE_SMS" | sed -E 's/:[^,]*//g; s/sm_?//g'); \
    CARGO_PROFILE_RELEASE_DEBUG=none CARGO_PROFILE_RELEASE_STRIP=debuginfo \
        CLUMSY_BUNDLE_SMS="$sms" CLUMSY_KERNEL_BUNDLE="$store" \
        cargo build --locked --release -p clumsy-inference --bin clumsy-inference --features cuda,hip,bundle,image-io; \
    install target/release/clumsy-inference /usr/local/bin/clumsy-inference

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
FROM ubuntu:24.04 AS runtime
LABEL org.opencontainers.image.source="https://github.com/Wireless4024/clumsy-tensor" \
      org.opencontainers.image.description="Clumsy inference server for CUDA and HIP. The host supplies the NVIDIA driver. See /usr/share/doc/clumsy-inference/licenses/ for the ROCm device library notice."
COPY --from=hip-libs /runtime/ /opt/rocm/
RUN apt-get update && apt-get install -y --no-install-recommends \
       ca-certificates libdrm2 libdrm-amdgpu1 libelf1t64 libnuma1 \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig \
    && install -d -o 1000 -g 1000 /var/lib/clumsy
COPY --from=builder /usr/local/bin/clumsy-inference /usr/local/bin/
COPY LICENSE-* NOTICE.md clumsy-inference/LICENSE-AUDIO-DEPENDENCIES clumsy-inference/LICENSE-PILLOW clumsy-inference/LICENSE-TORCHAUDIO clumsy-inference/THIRD_PARTY_NOTICES.md /usr/share/doc/clumsy-inference/
# Retain the builder's package notice even when the kernels use no ROCm bitcode.
COPY --from=build-sdk /opt/rocm-7.2.4/share/doc/rocm-device-libs/LICENSE.TXT /usr/share/doc/clumsy-inference/licenses/rocm-device-libs.txt
ENV HOME=/var/lib/clumsy RUST_BACKTRACE=1
USER 1000:1000
RUN clumsy-inference --help >/dev/null
EXPOSE 8000
# The server drains active requests on Ctrl+C.
STOPSIGNAL SIGINT
ENTRYPOINT ["/usr/local/bin/clumsy-inference"]
CMD ["serve", "--listen", "0.0.0.0:8000"]

# The optional local exporter shares the runtime binary. Keep the loose kernel
# archives in the builder, not in a second copy inside the runtime image.
FROM scratch AS release-files
COPY --from=runtime /usr/local/bin/clumsy-inference /clumsy-inference
COPY --from=builder /opt/clumsy-kernels/ /kernels/
COPY --from=runtime /usr/share/doc/clumsy-inference/ /notices/
COPY --from=runtime /opt/rocm/share/doc/ /notices/rocm/
COPY --from=builder /src/Cargo.lock /notices/

# Plain docker build still produces the runnable server.
FROM runtime AS server
