//! Explicit native numerical expansion pairs. Identity remains a Tensor no-op.
#[macro_export]
macro_rules! expansion_scalar_pairs {
    ($consumer:ident) => {
        $consumer! {
            fe32x2: ::clumsy_compute::FloatExpansion32<2> => [f32: f32, f64: f64];
            fe32x4: ::clumsy_compute::FloatExpansion32<4> => [f32: f32, f64: f64];
            fe64x2: ::clumsy_compute::FloatExpansion64<2> => [f32: f32, f64: f64];
            fe64x4: ::clumsy_compute::FloatExpansion64<4> => [f32: f32, f64: f64];
        }
    };
}
#[macro_export]
macro_rules! checked_cast_pairs {
    ($consumer:ident) => { $consumer! {
        f32: f32 => [fe32x2: ::clumsy_compute::FloatExpansion32<2>, fe32x4: ::clumsy_compute::FloatExpansion32<4>, fe64x2: ::clumsy_compute::FloatExpansion64<2>, fe64x4: ::clumsy_compute::FloatExpansion64<4>];
        f64: f64 => [fe32x2: ::clumsy_compute::FloatExpansion32<2>, fe32x4: ::clumsy_compute::FloatExpansion32<4>, fe64x2: ::clumsy_compute::FloatExpansion64<2>, fe64x4: ::clumsy_compute::FloatExpansion64<4>];
        fe32x2: ::clumsy_compute::FloatExpansion32<2> => [fe32x4: ::clumsy_compute::FloatExpansion32<4>, fe64x2: ::clumsy_compute::FloatExpansion64<2>, fe64x4: ::clumsy_compute::FloatExpansion64<4>];
        fe32x4: ::clumsy_compute::FloatExpansion32<4> => [fe32x2: ::clumsy_compute::FloatExpansion32<2>, fe64x2: ::clumsy_compute::FloatExpansion64<2>, fe64x4: ::clumsy_compute::FloatExpansion64<4>];
        fe64x2: ::clumsy_compute::FloatExpansion64<2> => [fe32x2: ::clumsy_compute::FloatExpansion32<2>, fe32x4: ::clumsy_compute::FloatExpansion32<4>, fe64x4: ::clumsy_compute::FloatExpansion64<4>];
        fe64x4: ::clumsy_compute::FloatExpansion64<4> => [fe32x2: ::clumsy_compute::FloatExpansion32<2>, fe32x4: ::clumsy_compute::FloatExpansion32<4>, fe64x2: ::clumsy_compute::FloatExpansion64<2>];
    } };
}
