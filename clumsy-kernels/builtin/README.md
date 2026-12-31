# Clumsy's Built-in CUDA Artifacts

This package is only an optional **build dependency** of `clumsy-kernels`.
The facade's `cuda` feature activates it through `cuda-carrier`, and `kernel-*`
selectors weakly forward the chosen artifact dependencies. `built-in` selects the ordinary catalogue;
individual selectors can choose fewer families. With the facade's defaults
disabled, `cuda` alone selects no device artifacts. `built-in` alone does not
activate the carrier. The [family catalogue](../families.rs) owns the module
identities, including the optional GGML family.
It has no GPU runtime, algorithm implementation, kernel registry or resource owner.
The explicit artifact dependencies supply the inventory; the build script packages
their PTX with the shared `ModuleBuilder`. Host preparation crates remain independent.

## Registry packages

Cargo parses artifact dependencies only under `-Z bindeps`, and the facade's
default `built-in` feature names this package through weak dependency features.
A registry consumer would therefore need that flag to build at all. [`tools/strip-cuda-carrier.py`](../../tools/strip-cuda-carrier.py)
removes `cuda-carrier`, this dependency and every feature value that forwards to
it from the `clumsy-kernels` manifest of an exported tree before it is packaged.
The selectors stay as empty features, so a consumer naming one still resolves.
That package's `cuda` feature builds no PTX of its own. Embed the archives with
`download-kernels` or a [`CLUMSY_KERNEL_BUNDLE`](../README.md#compressed-distribution-and-embedding)
store, or supply images at run time through [`CLUMSY_KERNEL_IMAGES`](../../docs/src/backends/cuda.md)
or `Device::cuda_with_images`. The [installation guide](../../docs/src/getting-started/installation.md#gpu-kernels-for-a-registry-package)
shows the options for CUDA and HIP.
[`tools/prepare-publication.py`](../../tools/prepare-publication.py) runs the strip
together with the other changes an export needs before its packages are uploaded.

Original carrier code uses MIT OR Apache-2.0. Embedded images retain the terms
of their kernel source, linked compute code and device libraries. Their notices
must be considered for the actual binary distribution; see the workspace
[source and distribution inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/NOTICE.md#source-packages-and-linked-distributions).
