# Windows installation

Windows support is **unfinished**. This page separates host compilation,
offline device compilation, DLL loading, and execution on a GPU. Start with the
CPU example; native GPU numerical execution remains unverified. To build on
Linux and only run on Windows, see [Cross-compiling](cross-compiling.md).

## Choose your route

| Goal | Required setup | Where to start |
| --- | --- | --- |
| CPU Tensor and autograd | Git, MSVC C++ build tools, a Windows SDK, the pinned Rust nightly and target compiler builtins for BF16 | [Host tools](#1-install-the-host-tools), then [the CPU example](#2-start-with-the-cpu-example) |
| Compile CUDA images offline | Host tools, the full LLVM development archive and its static dependencies, the CUDA SDK and Rust GPU components | [LLVM development package](#llvm-development-package), then [session configuration](#4-configure-this-powershell-session) and the CUDA build recipes below |
| Compile HIP images with the required pass | ROCm, a GNU-LLVM Rust host, its matching Rust LLVM SDK and LLVM-MinGW, plus a separate TableGen SDK | [Required HIP pass on Windows](#required-hip-pass-on-windows); the MSVC-only setup cannot load this pass |
| Run native GPU operations | Compatible hardware and drivers, followed by device initialization, transfer and numerical checks | [Remaining Windows work](#remaining-windows-work); offline builds do not qualify execution |

The paths `F:\workspaces\clumsy-tensor` and `F:\SDK` below are **example locations**
from the tested setup, not required drive letters. Replace them consistently with
your own checkout and SDK locations. Commands are PowerShell commands, with build
commands run from the source root. Version numbers record tested combinations;
they are not a promise that every newer SDK works unchanged.

For Linux development in a container, use the separate
[development-container guide](devcontainers.md). Return to the
[installation hub](installation.md) for the overall prerequisite list.

`vendor-library` managed SDK profiles and `cargo xtask dist inference` currently
target Linux. Windows setup uses the SDK installations described below.

## 1. Install the host tools

Install Git and the [MSVC prerequisites for Rust](https://rust-lang.github.io/rustup/installation/windows-msvc.html):
**both** the C++ x64/x86 build tools and a Windows SDK. On a fresh machine,
select **Desktop development with C++** in the Visual Studio installer and
include a Windows SDK. Rust alone does not supply the Windows linker and system
import libraries. Build Tools are sufficient; the full Visual Studio IDE is
optional. See Microsoft's [C++ installation guide](https://learn.microsoft.com/en-us/cpp/build/vscpp-step-0-installation)
for the installer choices.

Use an administrator PowerShell for SDK installation. This layout keeps the new
toolchain in the example F: directories:

```powershell
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force F:\SDK\downloads, F:\SDK\tmp | Out-Null
$env:TEMP = 'F:\SDK\tmp'
$env:TMP = $env:TEMP
```

Install current [MSVC Build Tools](https://learn.microsoft.com/en-us/cpp/overview/acquire-msvc).
The commands use Visual Studio Build Tools 2026 with MSVC 14.52. This command adds the C++ tools; it assumes the Windows SDK
is already installed as described above:

```powershell
Invoke-WebRequest -UseBasicParsing `
  https://aka.ms/vs/stable/vs_buildtools.exe `
  -OutFile F:\SDK\downloads\vs_buildtools.exe

& F:\SDK\downloads\vs_buildtools.exe --quiet --wait --norestart --nocache `
  --installPath F:\SDK\VSBuildTools `
  --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64
```

The VM already had the Windows SDK. On a machine without one, also select a
Windows SDK in the installer. Microsoft's
[installation location rules](https://learn.microsoft.com/en-us/visualstudio/install/change-installation-locations)
apply: shared/system components can still occupy C:, and an existing shared
installation cannot simply be moved by changing `--installPath`.

Install Rust in its own F: directories before running Cargo:

```powershell
$env:CARGO_HOME = 'F:\SDK\Rust\cargo'
$env:RUSTUP_HOME = 'F:\SDK\Rust\rustup'
[Environment]::SetEnvironmentVariable('CARGO_HOME', $env:CARGO_HOME, 'User')
[Environment]::SetEnvironmentVariable('RUSTUP_HOME', $env:RUSTUP_HOME, 'User')

Invoke-WebRequest -UseBasicParsing `
  https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-msvc/rustup-init.exe `
  -OutFile F:\SDK\downloads\rustup-init.exe
& F:\SDK\downloads\rustup-init.exe -y --default-host x86_64-pc-windows-msvc `
  --default-toolchain none
$env:Path = "$env:CARGO_HOME\bin;$env:Path"
rustup toolchain install nightly-2026-12-16 --profile minimal --component llvm-tools
rustup default nightly-2026-12-16
rustc --version --verbose
cargo --version
```

Add `F:\SDK\Rust\cargo\bin` to the user PATH for new terminals. An existing SSH
service or terminal may retain its old environment; explicitly set the process
variables above in that session. See
[rustup's custom installation guidance](https://rust-lang.github.io/rustup/installation/index.html).

The workspace pins `nightly-2026-12-16` as its last known working baseline and
updates the pin for each release after validating a newer nightly. Nightly is
an ongoing requirement; newer nightlies are intended to work subject to the
[backend toolchain requirements](installation.md#rust-toolchain).

On baseline x64, LLVM emits calls to `__truncsfbf2` and `__truncdfbf2`
when narrowing to BF16. `llvm-tools` supplies the compiler, not these
target runtime functions. If the final link reports either symbol missing,
use a matching Windows compiler-rt builtins library that defines both;
pass its full `.lib` path to the final linker with `-C link-arg=...` in
the target's Cargo rustflags. The BF16 path has not been run on Windows.

## 2. Start with the CPU example

Clone the repository once, or use your existing checkout:

```powershell
New-Item -ItemType Directory -Force F:\workspaces | Out-Null
Set-Location F:\workspaces
git clone https://github.com/Wireless4024/clumsy-tensor.git
Set-Location clumsy-tensor
```

The checkout includes `vendor/cudaforge` and `vendor/tblgen`; no sibling repository
is required. An archive of the tracked source includes both directories too.
Preserve the per-crate license files when copying or extracting it.

```powershell
Set-Location F:\workspaces\clumsy-tensor
$env:CLUMSY_DEVICE = 'cpu'

cargo run --release --locked -j 2 -p clumsy-tensor `
  --no-default-features `
  --example parameter_sensitivity -- --dtype f64
```

Source: [parameter_sensitivity.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs).

The passing fixture reports loss JVP `11`, joint curvature `41`, Taylor and
repeated-JVP coefficients `[2.5, 11, 21.5, -3, 2]`, and retained coefficient
gradient `[2, -2]`, followed by `PARAMETER_SENSITIVITY_OK Cpu F64`.
Repeat with `--dtype f32` for the other floating dtype.

This command does not require CUDA, ROCm, libclang or the LLVM development SDK.
Later commands reuse the build outputs. To repeat a clean build, run
`cargo clean` from this checkout before the command; preserve installed SDKs.

The [inference CLI](../inference/serving.md) also builds tokenizer and HTTPS
dependencies. For its default Hub support, consult the TLS dependency's
[Windows build requirements](https://aws.github.io/aws-lc-rs/requirements/windows.html).
The CPU fixture above covers Tensor and autograd; the complete inference
service remains unqualified on Windows.

## 3. Install optional GPU SDKs on F:

These are compiler/header/library installations. A GPU driver and a physical
device are separate requirements for GPU execution.

### LLVM development package

Use the full
[LLVM 23.1.5 Windows development archive](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.5),
`clang+llvm-23.1.5-x86_64-pc-windows-msvc.tar.xz`. The ordinary toolchain installer
does not contain the same development libraries.

```powershell
Invoke-WebRequest -UseBasicParsing `
  'https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.5/clang%2Bllvm-23.1.5-x86_64-pc-windows-msvc.tar.xz' `
  -OutFile F:\SDK\downloads\llvm-23.1.5.tar.xz
New-Item -ItemType Directory -Force F:\SDK\LLVM-23.1.5 | Out-Null
tar.exe -xf F:\SDK\downloads\llvm-23.1.5.tar.xz `
  -C F:\SDK\LLVM-23.1.5 --strip-components 1
& F:\SDK\LLVM-23.1.5\bin\llvm-config.exe --version
& F:\SDK\LLVM-23.1.5\bin\llvm-config.exe --system-libs
```

Check for `bin\libclang.dll`, `bin\llvm-config.exe` and
`lib\LLVMTableGen.lib`. Header generation only needs libclang; Rust device
compilation also builds the TableGen wrapper and links LLVM development libraries.

#### Complete the LLVM static dependencies

The tested Windows archive advertises `zs.lib`, `zstd_static.lib` and `xml2s.lib`
but omits them. Its `llvm-config` also reports a path from the packaging machine
for zstd. The vendored TableGen build script now recognizes Windows absolute
library paths; the actual library files still have to be installed. This is
consistent with the upstream [Windows archive packaging issue](https://github.com/llvm/llvm-project/issues/172890).

Use the dependency versions in the
[LLVM 23.1.5 Windows release recipe](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.5/llvm/utils/release/build_llvm_release.bat):

| Dependency | Source |
| --- | --- |
| zlib 1.3.2 | [Official release archive](https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz) |
| zstd 1.5.7 | [Official release archive](https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz) |
| libxml2 2.9.12 | [Official source archive](https://gitlab.gnome.org/GNOME/libxml2/-/archive/v2.9.12/libxml2-v2.9.12.tar.gz) |

Download and extract the dependency sources, retaining their license files:

```powershell
$sources = @(
  @('zlib-1.3.2', 'https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz'),
  @('zstd-1.5.7', 'https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz'),
  @('libxml2-2.9.12', 'https://gitlab.gnome.org/GNOME/libxml2/-/archive/v2.9.12/libxml2-v2.9.12.tar.gz')
)
foreach ($source in $sources) {
    $archive = "F:\SDK\downloads\$($source[0]).tar.gz"
    $directory = "F:\SDK\sources\$($source[0])"
    Invoke-WebRequest -UseBasicParsing $source[1] -OutFile $archive
    New-Item -ItemType Directory -Force $directory | Out-Null
    tar.exe -xf $archive -C $directory --strip-components 1
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $($source[0])" }
}

Invoke-WebRequest -UseBasicParsing `
  https://github.com/Kitware/CMake/releases/download/v4.5.0/cmake-4.5.0-windows-x86_64.zip `
  -OutFile F:\SDK\downloads\cmake.zip
Expand-Archive F:\SDK\downloads\cmake.zip -DestinationPath F:\SDK\packages\cmake -Force
New-Item -ItemType Directory -Force F:\SDK\CMake | Out-Null
Copy-Item F:\SDK\packages\cmake\cmake-4.5.0-windows-x86_64\* `
  -Destination F:\SDK\CMake -Recurse -Force
```

The portable [CMake release](https://github.com/Kitware/CMake/releases/tag/v4.5.0)
used here is 4.5.0.

The following commands build static Release libraries with the same C runtime
mode as the LLVM archive, using the `Visual Studio 18 2026` generator.

```powershell
$cmake = 'F:\SDK\CMake\bin\cmake.exe'
$common = @(
  '-G', 'Visual Studio 18 2026', '-A', 'x64',
  '-DCMAKE_INSTALL_PREFIX=F:/SDK/LLVM-23.1.5',
  '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded',
  '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DBUILD_SHARED_LIBS=OFF'
)

& $cmake @common -S F:/SDK/sources/zlib-1.3.2 -B F:/SDK/build/llvm23-vs2026/zlib `
  -DZLIB_BUILD_TESTING=OFF -DZLIB_BUILD_SHARED=OFF `
  -DZLIB_BUILD_STATIC=ON -DZLIB_INSTALL=ON
& $cmake --build F:/SDK/build/llvm23-vs2026/zlib --config Release --parallel 2
& $cmake --install F:/SDK/build/llvm23-vs2026/zlib --config Release

& $cmake @common -S F:/SDK/sources/zstd-1.5.7/build/cmake -B F:/SDK/build/llvm23-vs2026/zstd `
  -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF `
  -DZSTD_BUILD_SHARED=OFF -DZSTD_BUILD_STATIC=ON
& $cmake --build F:/SDK/build/llvm23-vs2026/zstd --config Release --parallel 2
& $cmake --install F:/SDK/build/llvm23-vs2026/zstd --config Release

& $cmake @common -S F:/SDK/sources/libxml2-2.9.12 -B F:/SDK/build/llvm23-vs2026/xml2 `
  -DLIBXML2_WITH_ICONV=OFF -DLIBXML2_WITH_LZMA=OFF -DLIBXML2_WITH_ZLIB=OFF `
  -DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_PROGRAMS=OFF -DLIBXML2_WITH_TESTS=OFF
& $cmake --build F:/SDK/build/llvm23-vs2026/xml2 --config Release --parallel 2
& $cmake --install F:/SDK/build/llvm23-vs2026/xml2 --config Release

# llvm-config advertises this shorter name for the same static XML library.
Copy-Item F:\SDK\LLVM-23.1.5\lib\libxml2s.lib F:\SDK\LLVM-23.1.5\lib\xml2s.lib
```

Stop if a configure/build/install command fails. Do not hide missing libraries
or unresolved symbols by dropping linker inputs.

### CUDA

The [CUDA 13.5 component manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.0.json)
lists official Windows ZIP packages. This installs the components used here:

```powershell
$manifest = Invoke-RestMethod `
  https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.0.json
$cuda = 'F:\SDK\CUDA-13.5'
New-Item -ItemType Directory -Force $cuda | Out-Null

foreach ($name in @('cuda_nvcc','cuda_cudart','cuda_nvrtc','libnvvm','cuda_crt','cccl','libcublas')) {
    $package = $manifest.$name.'windows-x86_64'
    $zip = "F:\SDK\downloads\$name.zip"
    $stage = "F:\SDK\packages\$name"
    Invoke-WebRequest -UseBasicParsing `
      ("https://developer.download.nvidia.com/compute/cuda/redist/" + $package.relative_path) `
      -OutFile $zip
    Expand-Archive $zip -DestinationPath $stage -Force
    $root = @(Get-ChildItem $stage -Directory)
    if ($root.Count -ne 1) { throw "Expected one archive directory for $name" }
    Get-ChildItem $root.FullName | Copy-Item -Destination $cuda -Recurse -Force
}
& "$cuda\bin\ptxas.exe" --version
```

Keep the extracted component notices. CUDA 13.5 puts several DLLs under `bin\x64`, while `ptxas.exe`
and `nvcc.exe` are under `bin`.

### ROCm

The [ROCm 10.1 Windows instructions](https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html)
provide a portable archive. The gfx120X SDK was used for the selected gfx1201
compiler target:

```powershell
Invoke-WebRequest -UseBasicParsing `
  https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx120X-all-10.1.0.tar.gz `
  -OutFile F:\SDK\downloads\rocm-10.1.0-gfx120X.tar.gz
New-Item -ItemType Directory -Force F:\SDK\ROCm-10.1.0 | Out-Null
tar.exe -xf F:\SDK\downloads\rocm-10.1.0-gfx120X.tar.gz -C F:\SDK\ROCm-10.1.0
```

This archive has `include`, `bin` and `lib` directly beneath the extraction
directory. It supplies `amdhip64_7.dll`, `libhipblaslt.dll` and compiler libraries.
Keep its accompanying notices and data files.

## 4. Configure this PowerShell session

```powershell
$env:CARGO_HOME = 'F:\SDK\Rust\cargo'
$env:RUSTUP_HOME = 'F:\SDK\Rust\rustup'
$env:CUDA_PATH = 'F:\SDK\CUDA-13.5'
$env:CUDA_HOME = $env:CUDA_PATH
$env:HIP_PATH = 'F:\SDK\ROCm-10.1.0'
$env:TABLEGEN_230_PREFIX = 'F:\SDK\LLVM-23.1.5'
$env:LIBCLANG_PATH = "$env:TABLEGEN_230_PREFIX\bin"
$env:CLUMSY_LIBDEVICE = "$env:CUDA_PATH\nvvm\libdevice\libdevice.10.bc"
$env:CLUMSY_ROCM_BITCODE = "$env:HIP_PATH\lib\llvm\amdgcn\bitcode"
$env:Path = "$env:CARGO_HOME\bin;$env:TABLEGEN_230_PREFIX\bin;$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:HIP_PATH\bin;$env:Path"
Remove-Item Env:CUDAFORGE_HOME -ErrorAction SilentlyContinue
```

Windows CUDA, HIP and hipBLASLt bindings use the checked-in declarations by
default, as on Linux x86-64. `vendor-header` is optional: it regenerates them
from the installed SDK headers and needs libclang. `cublaslt` always generates
its bindings from the SDK's `cublasLt.h`, so it needs libclang as well. With the GNU-LLVM toolchain bindgen currently fails
on the C++ hipBLASLt header, so omit `vendor-header` when `hipblaslt` is enabled
there.
SDK roots select headers and contribute DLL candidates; PATH lets Windows
resolve dependent DLLs. Exact
`CLUMSY_CUDA_LIBRARY`, `CLUMSY_HIP_LIBRARY`, `CLUMSY_CUBLASLT_LIBRARY` and
`CLUMSY_HIPBLASLT_LIBRARY` overrides remain authoritative.

The checkout's Cargo configuration links MSVC targets with the static C runtime,
matching the official LLVM archive's `/MT` libraries. It also reserves an 8 MiB
main thread stack for Windows executables on both MSVC and GNU targets. This is
separate from the 16 MiB Rust thread-stack default used by Cargo-launched tests.

Nested cross builds also need explicit **host** flags: Cargo normally drops
target Rust flags from host build scripts when `--target` is present. Enable
nightly [host configuration](https://doc.rust-lang.org/nightly/cargo/reference/unstable.html#host-config)
in this Windows session so the TableGen host executable uses the static CRT
while the device retains its own compiler flags:

```powershell
$env:CARGO_UNSTABLE_HOST_CONFIG = 'true'
$env:CARGO_UNSTABLE_TARGET_APPLIES_TO_HOST = 'true'
$env:CARGO_TARGET_APPLIES_TO_HOST = 'false'
$env:CARGO_HOST_RUSTFLAGS = '-Ctarget-cpu=native -Ctarget-feature=+crt-static'
```

These inherited host settings reach the Cargo subprocess started by `xtask`;
passing host options only to the outer Cargo invocation does not configure
that subprocess. NVPTX/AMDGPU retain their own target flags.

Use a recent MSVC linker for the LLVM archive. Unresolved C++ standard-library
entry points can indicate an older toolset. Microsoft's
[binary compatibility rule](https://learn.microsoft.com/en-us/cpp/porting/binary-compat-2015-2017)
requires a linker at least as recent as the libraries it consumes.

## 5. Compile and probe libraries without a GPU

```powershell
cargo build --release --locked -j 2 -p clumsy-gpu-driver `
  --no-default-features --features cublaslt,hipblaslt,vendor-header

cargo test --release --locked -j 2 -p clumsy-gpu-driver `
  --no-default-features --features cublaslt,hipblaslt,vendor-header --test loading

cargo run --release --locked -j 2 -p clumsy-gpu-driver `
  --no-default-features --features cublaslt,hipblaslt,vendor-header `
  --example probe_native_libraries -- hip cublaslt hipblaslt
```

Source: [probe_native_libraries.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/examples/probe_native_libraries.rs).

The probe uses the production loaders and resolves every selected export. It
does not call device initialization, create streams or BLAS handles, allocate
GPU memory, or launch kernels. Successful output has one `NATIVE_LIBRARY_OK`
line per library. This is more limited than testing those operations.

To probe an installed NVIDIA driver, pass `cuda` to the same example. A missing
`nvcuda.dll` produces Windows error 126. CUDA toolkit and cuBLASLt availability
do not imply a driver is installed.

The default loading tests run without a GPU. Their ignored device-copy test
requires hardware; run it only on a machine with the selected GPU available.

## 6. Offline device builds

Build a small CUDA image without initializing a device:

```powershell
rustup component add rust-src llvm-tools llvm-bitcode-linker
rustup target add nvptx64-nvidia-cuda

$messages = cargo build --release --locked -j 2 -p clumsy-kernels `
  --no-default-features `
  --features cuda,vendor-header,kernel-udiv,dtype-f32,dtype-f64 `
  --message-format=json
if ($LASTEXITCODE -ne 0) { throw 'CUDA build failed' }
$ptx = @($messages | ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object { $_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'clumsy_kernels_unary' } |
  ForEach-Object { $_.filenames } | Where-Object { $_ -like '*.ptx' })
if ($ptx.Count -ne 1) { throw "Expected one selected PTX artifact, got $($ptx.Count)" }

New-Item -ItemType Directory -Force target\windows-smoke | Out-Null
Copy-Item $ptx[0] target\windows-smoke\unary.ptx -Force
& "$env:CUDA_PATH\bin\ptxas.exe" -arch=sm_89 -O3 `
  target\windows-smoke\unary.ptx -o target\windows-smoke\unary.cubin
if ($LASTEXITCODE -ne 0) { throw 'PTX assembly failed' }
```

This selects scalar-division kernels for F32 and F64, including retained backward.
The checkout selects SM89/PTX8.8 explicitly, so compilation does not need GPU
discovery. Select the architecture of your GPU before using the resulting image.

### Larger CUDA builds on Windows

The stock nightly's `llvm-bitcode-linker` does not expand the response files
that rustc supplies for longer Windows argument lists. Rust switches at an
estimated 6 KiB. Affected builds can report missing `--target` and `--output`
before LLVM linking.

The optional [local tool](https://github.com/Wireless4024/clumsy-tensor/blob/main/vendor/llvm-bitcode-linker/README.md) adds
in-process decoding of rustc's response format before the existing CLI parser.
Its LLVM linking, optimization and code-generation steps are unchanged.
Install it separately from the rustup-managed compiler:

```powershell
cargo install --locked --path vendor/llvm-bitcode-linker `
  --root F:\SDK\clumsy-bitcode-linker

Copy-Item vendor\llvm-bitcode-linker\LICENSE-MIT, `
  vendor\llvm-bitcode-linker\LICENSE-APACHE, `
  vendor\llvm-bitcode-linker\UPSTREAM.md F:\SDK\clumsy-bitcode-linker
```

The native [scheduler wrapper](../development/cuda-debugging.md#cuda-scheduler)
can use this response-aware tool as its delegate. Select the delegate through
`CLUMSY_NVPTX_BITCODE_LINKER`, then select the native wrapper in NVPTX rustflags.
The target's linker environment setting alone did not reach the artifact
invocation in the tested Cargo nightly. The following example uses checkout and
tool paths without whitespace; the scheduler guide gives the Cargo array form
for paths containing spaces.

```powershell
cargo build --release --locked -p xtask --target-dir target
$env:CLUMSY_NVPTX_BITCODE_LINKER = 'F:/SDK/clumsy-bitcode-linker/bin/llvm-bitcode-linker.exe'
$scheduler = & .\target\release\xtask.exe nvptx-linker
if ($LASTEXITCODE -ne 0) { throw 'Scheduler preparation failed' }
$deviceFlagsJson = & .\target\release\xtask.exe rustflags cuda `
  --sm 89 --ptx 8.8 --core installed --debuginfo line-directives-only
if ($LASTEXITCODE -ne 0) { throw 'Device flag query failed' }
$deviceFlags = @($deviceFlagsJson | ConvertFrom-Json)
$env:CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS = (
  $deviceFlags + "-Clinker=$scheduler"
) -join ' '

cargo build --release --locked -j 2 -p clumsy-tensor `
  --no-default-features --features cuda,vendor-header,hamiltonian-kernels `
  --example scientific
```

Source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

Keep these flags in the NVPTX target variable: this command also builds host
code, so a global `CARGO_ENCODED_RUSTFLAGS` would apply device flags to it.
These are session-local settings. The installed replacement survives `cargo
clean`, and the original rustup-managed linker remains available.

The scheduler executable is rebuilt after `cargo clean`; the delegate installed
under `F:\SDK` is separate. Keep that delegate in its own directory without
`llc.exe`, so Windows executable search cannot bypass the scheduling shim.
For response-file support with stock scheduling, append the delegate's own
`-Clinker=F:/SDK/clumsy-bitcode-linker/bin/llvm-bitcode-linker.exe` argument instead
of the scheduler path. With `xtask cuda`, select an explicit linker through
`CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER`, or use `--no-scheduler-overrides` to leave
a Cargo-configured linker in control. xtask constructs its own device rustflags;
the ordinary-Cargo target-rustflags recipe above does not select its linker.

The response-file expansion handles large exported-symbol lists. The upstream
`llvm-link` child
still receives input paths as ordinary arguments; exceptionally large input
path lists remain a separate unqualified limit. Use the selected nightly's
`llvm-tools` component for `llvm-link`, `opt` and `llc`. No GPU is required for
these compiler checks.

### Required HIP pass on Windows

The required pass works with the **Windows GNU-LLVM Rust host**. Stock Windows
MSVC rustc statically links LLVM without exporting its C++ interface. Installing
another LLVM SDK cannot add those exports to rustc. The builder now diagnoses
that host mismatch before attempting the plugin build. See Rust's
[LLVM-plugin tracking issue](https://github.com/rust-lang/rust/issues/127577)
and [GNU-LLVM host documentation](https://doc.rust-lang.org/nightly/rustc/platform-support/windows-gnullvm.html).

Install the GNU-LLVM toolchain alongside MSVC; it does not change the default
Rust toolchain or the application's Windows ABI. The plugin uses the selected
compiler's own LLVM DLL, preserving both the early global-pointer pass and the
later shared-memory/atomic pass inside rustc.

The setup has two development-tool roles:

| Role | Tools |
| --- | --- |
| Pass compiled into rustc's process | Headers/configuration from the matching Rust LLVM development archive, the selected rustc's LLVM DLL, and the LLVM-MinGW compiler used by that Rust build. |
| TableGen and the author tools | MSYS2 CLANG64 LLVM 23.1.5, including its static TableGen libraries and libc++ runtime. |

Keep `LLVM_CONFIG` and `TABLEGEN_230_PREFIX` separate. MSYS2's own LLVM DLL is
appropriate for its TableGen tools; the pass must import Rust's LLVM DLL.
The production builder finds that DLL under the selected rustc sysroot, rather
than selecting an LLVM library from PATH or linking a second LLVM statically.

#### Install the additional compiler tools

The following uses the same F: installation layout as the preceding sections:

```powershell
$hipToolchain = 'nightly-2026-12-16-x86_64-pc-windows-gnullvm'
rustup toolchain install $hipToolchain --profile minimal `
  --component rust-src --component llvm-tools
rustc +$hipToolchain --version --verbose

# Obtain LLVM headers and generated configuration for this exact Rust build.
$rustRevision = ((& rustc +$hipToolchain --version --verbose |
  Select-String '^commit-hash:').Line -replace '^commit-hash:\s*', '').Trim()
if (-not $rustRevision) { throw 'rustc did not report its revision' }
$rustDevUrl = "https://ci-artifacts.rust-lang.org/rustc-builds/$rustRevision/rust-dev-nightly-x86_64-pc-windows-gnullvm.tar.xz"
Invoke-WebRequest -UseBasicParsing $rustDevUrl `
  -OutFile F:\SDK\downloads\rust-dev-gnullvm.tar.xz
New-Item -ItemType Directory -Force F:\SDK\RustLLVM-20261216 | Out-Null
tar.exe -xf F:\SDK\downloads\rust-dev-gnullvm.tar.xz `
  -C F:\SDK\RustLLVM-20261216 --strip-components 1
if ($LASTEXITCODE -ne 0) { throw 'Rust LLVM extraction failed' }

# C++ compiler/runtime used by the tested Rust CI build.
Invoke-WebRequest -UseBasicParsing `
  https://github.com/mstorsjo/llvm-mingw/releases/download/20251104/llvm-mingw-20251104-ucrt-x86_64.zip `
  -OutFile F:\SDK\downloads\llvm-mingw-20251104-ucrt-x86_64.zip
tar.exe -xf F:\SDK\downloads\llvm-mingw-20251104-ucrt-x86_64.zip -C F:\SDK
if ($LASTEXITCODE -ne 0) { throw 'LLVM-MinGW extraction failed' }
```

The HIP recipe selects the `gnullvm` host of the pinned nightly with
LLVM 23.1.7. Its [CI compiler setup](https://github.com/rust-lang/rust/blob/2c3183f9cef74f42992e26affac98c07c2e24ac2/src/ci/scripts/install-mingw.sh)
uses LLVM-MinGW 20251104, whose C++ compiler is Clang 21.1.5. This compiler
builds the pass against **LLVM 23 headers and the LLVM 23 DLL**; it does not
change the device optimizer to LLVM 21.

`rust-dev` is a CI development archive, distinct from the `rustc-dev` rustup
component. Its availability is subject to CI retention. After changing the
Rust nightly, obtain that build's headers/configuration and check its CI C++
toolchain choice again. A matching LLVM major alone is not a C++ ABI guarantee.

Install the coherent [MSYS2 CLANG64 development packages](https://packages.msys2.org/packages/mingw-w64-clang-x86_64-llvm)
for TableGen. The minimal archive needs its package keyring initialized:

```powershell
Invoke-WebRequest -UseBasicParsing `
  https://github.com/msys2/msys2-installer/releases/download/nightly-x86_64/msys2-base-x86_64-latest.tar.xz `
  -OutFile F:\SDK\downloads\msys2-base-x86_64.tar.xz
tar.exe -xf F:\SDK\downloads\msys2-base-x86_64.tar.xz -C F:\SDK
if ($LASTEXITCODE -ne 0) { throw 'MSYS2 extraction failed' }

$env:MSYSTEM = 'MSYS'
& F:\SDK\msys64\usr\bin\bash.exe --login -c `
  'pacman-key --init && pacman-key --populate msys2 && pacman -Syu --noconfirm --needed mingw-w64-clang-x86_64-clang mingw-w64-clang-x86_64-llvm'
if ($LASTEXITCODE -ne 0) { throw 'MSYS2 setup did not complete' }
```

Use CLANG64, which supplies UCRT and libc++; GCC-based UCRT64/MINGW64 and
the earlier MSVC LLVM SDK are different C++ environments. The package manager
also installs the LLVM runtime, compression/XML dependencies, Windows headers,
and import libraries. If a core MSYS2 update requests a new shell, reopen it
and finish the package installation before continuing. MSYS2 installs its
current package versions; this checkout requires LLVM 23.x for TableGen. Check
CLANG64's `llvm-config --version` before building if its repository has moved
to a newer LLVM major.

#### Configure and build

Run from `F:\workspaces\clumsy-tensor`. These settings are local to this
PowerShell session and replace the earlier MSVC TableGen settings:

```powershell
$hipToolchain = 'nightly-2026-12-16-x86_64-pc-windows-gnullvm'
$rustLlvm = 'F:\SDK\RustLLVM-20261216\rust-dev'
$pluginCxx = 'F:\SDK\llvm-mingw-20251104-ucrt-x86_64'
$env:LLVM_CONFIG = "$rustLlvm\bin\llvm-config.exe"
$env:OPT = "$rustLlvm\bin\opt.exe"
$env:CXX = "$pluginCxx\bin\clang++.exe"

$env:TABLEGEN_230_PREFIX = 'F:\SDK\msys64\clang64'
$env:LIBCLANG_PATH = "$env:TABLEGEN_230_PREFIX\bin"
$env:CC_x86_64_pc_windows_gnullvm = "$env:TABLEGEN_230_PREFIX\bin\clang.exe"
$env:CXX_x86_64_pc_windows_gnullvm = "$env:TABLEGEN_230_PREFIX\bin\clang++.exe"
$env:AR_x86_64_pc_windows_gnullvm = "$env:TABLEGEN_230_PREFIX\bin\llvm-ar.exe"
$env:Path = "$env:CARGO_HOME\bin;$env:TABLEGEN_230_PREFIX\bin;$pluginCxx\bin;$env:Path"

$env:CARGO_UNSTABLE_HOST_CONFIG = 'true'
$env:CARGO_UNSTABLE_TARGET_APPLIES_TO_HOST = 'true'
$env:CARGO_TARGET_APPLIES_TO_HOST = 'false'
$env:CARGO_HOST_RUSTFLAGS = '-Ctarget-cpu=native'
$env:CARGO_BUILD_JOBS = '2'

cargo +$hipToolchain run --release --locked -p xtask -- amdgpu `
  --family unary --gfx gfx1201 --wave 32 `
  --features kernel-udiv,dtype-f32,dtype-f64 --plugin require `
  --toolchain $hipToolchain
```

The explicit Cargo toolchain also builds `xtask` with the GNU ABI, and the device
build compiles the intrinsic generator's TableGen dependency for that host. The
target-specific `CC`/`CXX` settings keep that host work on CLANG64 while the
generic `CXX` selects the pass compiler.
`xtask amdgpu --toolchain` forwards the device toolchain to the shared builder;
the standalone `clumsy-kernels-artifact amdgpu` command has the same option.

The TableGen wrapper links the system libraries reported for its static
fallback archives as well as its shared LLVM dependency. This is needed for
the Windows registry, cryptography, COM and shell APIs used by static
`LLVMSupport`; the shared-library dependency query alone reports no such inputs.

The selected image is written to
`target\kernels\unary\gfx1201\release\selected\unary.gfx1201.hsaco`. The builder
checks the AMDGPU ELF, target, wave width and argument ABI before publishing it.

For the focused LLVM transformation check, use the matching Rust LLVM `opt`
configured above:

```powershell
cargo +$hipToolchain test --release --locked -p clumsy-kernels-artifact `
  --features cli --lib hsa::tests::global_pointer_annotation_preserves_address_space `
  -- --exact --ignored --nocapture
```

This compares the pass disabled/enabled, checking global address-space
preservation, unchanged generic raw-pointer addressing, and both atomic-memory
metadata tags. An arbitrary SDK's `opt` is not an equivalent host for a plugin
linked to Rust's LLVM DLL.

The [static shared-memory fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/static-shared-amdgpu.rs)
provides a small input for inspecting static LDS lowering. Offline lowering and
metadata checks do not establish numerical or synchronization behavior on a GPU.

`--plugin off` remains available for kernels without static shared-memory
declarations. It skips the pass prerequisites; it does not qualify static LDS.

#### Ordinary family builds

With the GNU-LLVM environment above, build the complete F32/F64 operation
catalogues for the three pointwise families. Dtype selectors without operation
selectors retain every operation supported by those dtypes:

```powershell
foreach ($family in @('binary', 'ternary', 'unary')) {
  cargo +$hipToolchain run --release --locked -p xtask -- amdgpu `
    --family $family --gfx gfx1201 --wave 32 `
    --features dtype-f32,dtype-f64 --plugin require --toolchain $hipToolchain
  if ($LASTEXITCODE -ne 0) { throw "HIP build failed: $family" }
}
```

The support families are selected as whole images. Each includes its supported
types; they do not accept `dtype-f32` or `dtype-f64` features:

```powershell
cargo +$hipToolchain run --release --locked -p xtask -- amdgpu `
  --family optim,indexing,conv,data,reduce,nn,transformer --gfx gfx1201 --wave 32 `
  --plugin require --toolchain $hipToolchain
```

The support families share one Cargo build, with `CARGO_BUILD_JOBS=2`
controlling parallelism. Leave the normal workgroup bounds in
place: 1024 for reduction, 256 for the other families. `--all-families` cannot
be combined with dtype selectors. These commands do not enable decimal device
exports, GGML or vendor-math variants, or start a GPU test.

Pointwise images are written to
`target/kernels/<family>/gfx1201/release/selected/<family>.gfx1201.hsaco`.
Support-family images are written to
`target/kernels/<family>/gfx1201/release/<family>.gfx1201.hsaco` and published
to the usual full image store. These are generated outputs of the
commands above.

The optimizer image includes F32 AdamW and F32/BF16 BNB8.

## Remaining Windows work

- Qualify device initialization, module loading, allocation, transfers, launches
  and numerical results on actual NVIDIA and AMD devices.
- Extend HIP compilation coverage to other pointwise dtypes and the optional
  decimal, GGML and vendor-math image configurations.
- Qualify the optional profiling feature separately.
- Add Windows managed SDK profiles and Windows release packaging.

The [scientific examples](scientific-examples.md) describe the workloads and
Linux GPU commands. Native Windows GPU execution needs its own qualification.
