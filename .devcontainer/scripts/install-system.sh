#!/usr/bin/env bash
set -euo pipefail

variant="${1:?expected cpu, nvidia, amdgpu or full}"
rocm_version="${2:-7.2.4}"
user_uid="${3:-1000}"
user_gid="${4:-1000}"
case "$variant" in cpu|nvidia|amdgpu|full) ;; *) echo "Unknown variant: $variant" >&2; exit 1 ;; esac
package_architecture="$(dpkg --print-architecture)"
if [[ "$variant" != cpu && "$package_architecture" != amd64 ]]; then
    echo "The native GPU development images currently target Linux x86_64." >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
# Package installation must not start services or create a reusable SSH identity.
printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d
chmod 0755 /usr/sbin/policy-rc.d
apt-get update
if ! command -v apt-fast >/dev/null 2>&1; then
    # Bootstrap only the signed repository tools before parallel downloads.
    apt-get install -y --no-install-recommends ca-certificates curl gnupg
    install -d -m 0755 /etc/apt/keyrings
    curl -fsSL 'https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xBC5934FD3DEBD4DAEA544F791E2824A7F22B44BD' \
        | gpg --batch --yes --dearmor -o /etc/apt/keyrings/apt-fast.gpg
    chmod 0644 /etc/apt/keyrings/apt-fast.gpg
    printf '%s\n' 'deb [signed-by=/etc/apt/keyrings/apt-fast.gpg] https://ppa.launchpadcontent.net/apt-fast/stable/ubuntu/ noble main' \
        > /etc/apt/sources.list.d/apt-fast.list
    apt-get update
    apt-get install -y --no-install-recommends apt-fast
fi
export _APTMGR=apt-get DOWNLOADBEFORE=true
apt-fast install -y --no-install-recommends \
    build-essential ca-certificates curl git gnupg pkg-config libssl-dev \
    python3 python3-venv ripgrep jq file unzip zip xz-utils \
    sudo gosu tini openssh-client openssh-server procps iproute2 less \
    libxext6 libxrender1 libxtst6 libxi6 libfreetype6
rm -f /etc/ssh/ssh_host_*

# Ubuntu 24.04 already supplies this account. Keep its name and home.
if ! id ubuntu >/dev/null 2>&1; then
    groupadd --gid "$user_gid" ubuntu
    useradd --uid "$user_uid" --gid "$user_gid" --create-home --shell /bin/bash ubuntu
else
    if [[ "$(id -g ubuntu)" != "$user_gid" ]]; then
        groupmod --gid "$user_gid" "$(id -gn ubuntu)"
    fi
    if [[ "$(id -u ubuntu)" != "$user_uid" ]]; then
        usermod --uid "$user_uid" ubuntu
    fi
fi
printf 'ubuntu ALL=(ALL) NOPASSWD:ALL\n' > /etc/sudoers.d/ubuntu
chmod 0440 /etc/sudoers.d/ubuntu
install -d -o ubuntu -g "$(id -gn ubuntu)" /home/ubuntu/.cargo /home/ubuntu/.rustup /workspaces/clumsy-tensor

# Host TableGen generation is part of workspace analysis, including CPU images.
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
    | gpg --batch --yes --dearmor -o /etc/apt/keyrings/llvm.gpg
printf 'deb [arch=%s signed-by=/etc/apt/keyrings/llvm.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-23 main\n' "$package_architecture" \
    > /etc/apt/sources.list.d/llvm23.list
apt-get update
apt-fast install -y --no-install-recommends \
    clang-23 lld-23 llvm-23-dev libclang-23-dev libpolly-23-dev \
    zlib1g-dev libzstd-dev cmake gdb libmpfr6
/usr/lib/llvm-23/bin/llvm-config --version
test -r /usr/lib/llvm-23/lib/libPolly.a
test -r /usr/lib/llvm-23/lib/libPollyISL.a

if [[ "$variant" == nvidia ]]; then
    # NVIDIA's base configures its repository. nvcc brings ptxas and libdevice
    # without the development image's full set of math libraries.
    cuda_minor="${CUDA_VERSION%.*}"
    apt-fast install -y --no-install-recommends "cuda-nvcc-${cuda_minor/./-}"
fi

if [[ "$variant" == amdgpu || "$variant" == full ]]; then
    curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
        | gpg --batch --yes --dearmor -o /etc/apt/keyrings/rocm.gpg
    printf 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/%s noble main\n' "$rocm_version" \
        > /etc/apt/sources.list.d/rocm.list
    # Prefer AMD's matching packages over Ubuntu's older ROCm packages.
    printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
        > /etc/apt/preferences.d/rocm-pin-600
    apt-get update
    # Rust uses the host LLVM tools and ROCm bitcode, not hipcc's LLVM stack.
    packages=(hip-runtime-amd rocm-device-libs)
    binaries=(/opt/rocm/lib/libamdhip64.so.7)
    if [[ "$variant" == full ]]; then
        # hip-dev pulls in hipcc and ROCm LLVM; its lld needs libxml2.
        packages+=(rocm-hip-runtime hip-dev hipblaslt rocm-smi-lib rocprofiler-sdk hsa-amd-aqlprofile libxml2)
        binaries+=(/opt/rocm/lib/llvm/bin/clang++ /opt/rocm/lib/llvm/bin/lld /opt/rocm/lib/librocprofiler-sdk.so.1)
    fi
    apt-fast install -y --no-install-recommends "${packages[@]}"
    printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf
    ldconfig
    test -r /opt/rocm/amdgcn/bitcode/ocml.bc
    test -r /opt/rocm/amdgcn/bitcode/ockl.bc
    for binary in "${binaries[@]}"; do
        libraries="$(ldd "$binary")"
        if [[ "$libraries" == *"not found"* ]]; then
            printf 'Unresolved libraries for %s:\n%s\n' "$binary" "$libraries" >&2
            exit 1
        fi
    done
fi

install -m 0755 /usr/local/share/clumsy-dev/entrypoint.sh /usr/local/bin/clumsy-dev-entrypoint
install -m 0755 /usr/local/share/clumsy-dev/start-sshd.sh /usr/local/bin/clumsy-sshd
install -m 0644 /usr/local/share/clumsy-dev/profile.sh /etc/profile.d/clumsy-dev.sh
install -m 0644 /usr/local/share/clumsy-dev/sshd_config /usr/local/etc/clumsy-sshd_config
apt-get clean
rm -rf /var/lib/apt/lists/*
