# Clumsy's Kernel Images

A build-only root for the device images. Compiled for a CUDA or AMD device
target, it asks Cargo to build each selected kernel family (`image-unary`,
`image-nn` and the rest) as its own library in one dependency graph. The crate
has no code of its own: it neither links nor embeds the images it requests, and
a host build of it is empty.

[Selecting device kernels](../../docs/src/kernels/build-configuration.md#selecting-device-kernels-for-iteration)
has the commands.
