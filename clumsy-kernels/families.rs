// One catalogue for runtime identities, artifact discovery and xtask selection.
// Keep built-in MODULES and selector order stable; runtime slots are resolved by name.
macro_rules! kernel_families {
    ($consumer:ident) => {
        $consumer! {
            Unary => UNARY(clumsy_kernels_unary, unary, "unary"),
            Data => DATA(clumsy_kernels_data, data, "data"),
            Nn => NN(clumsy_kernels_nn, nn, "nn"),
            Optim => OPTIM(clumsy_kernels_optim, optim, "optim"),
            Reduce => REDUCE(clumsy_kernels_reduce, reduce, "reduce"),
            Indexing => INDEXING(clumsy_kernels_indexing, indexing, "indexing"),
            Conv => CONV(clumsy_kernels_conv, conv, "conv"),
            Binary => BINARY(clumsy_kernels_binary, binary, "binary"),
            Ternary => TERNARY(clumsy_kernels_ternary, ternary, "ternary"),
            Ggml => GGML(clumsy_kernels_ggml, ggml, "ggml"),
            Transformer => TRANSFORMER(clumsy_kernels_transformer, transformer, "transformer"),
        }
    };
}
