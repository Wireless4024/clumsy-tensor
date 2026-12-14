//! Forward Conv1D versus singleton-height Conv2D on matched physical storage.
//!
//! CPU runs only tiny controls. Ignored native tests require an exact-target conv
//! image through CLUMSY_KERNEL_IMAGES; CLUMSY_CONV_LIFT_TIMING=1 also measures the
//! fixed sixteen case/dtype pairs. Policy probes compare paths on one backend;
//! they do not impose a strict CPU floating-point oracle on a native image.
use clumsy_compute::{
    BF16,
    DynLayout,
};
use clumsy_kernels_conv::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    PreparedConv1d,
    PreparedConv2d,
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvValue,
    },
};

const SUFFIX: usize = 11;

trait Sample: ConvValue {
    const NAME: &'static str;
    fn encode(value: f32) -> Self;
    fn decode(self) -> f32;
    fn bits(self) -> u32;
    fn poison() -> Self;
}
impl Sample for f32 {
    const NAME: &'static str = "f32";
    fn encode(value: f32) -> Self {
        value
    }
    fn decode(self) -> f32 {
        self
    }
    fn bits(self) -> u32 {
        self.to_bits()
    }
    fn poison() -> Self {
        Self::from_bits(0x7fc1_2345)
    }
}
impl Sample for BF16 {
    const NAME: &'static str = "bf16";
    fn encode(value: f32) -> Self {
        Self::from_f32(value)
    }
    fn decode(self) -> f32 {
        self.to_f32()
    }
    fn bits(self) -> u32 {
        u32::from(self.to_bits())
    }
    fn poison() -> Self {
        Self::from_bits(0x7fc1)
    }
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    name: &'static str,
    source: [usize; 3],
    weight: [usize; 3],
    source_strides: [usize; 3],
    weight_strides: [usize; 3],
    origins: [usize; 3],
    config: Conv1dConfig,
}
impl Geometry {
    fn dense(name: &'static str, source: [usize; 3], weight: [usize; 3], config: Conv1dConfig) -> Self {
        Self {
            name,
            source,
            weight,
            source_strides: [source[1] * source[2], source[2], 1],
            weight_strides: [weight[1] * weight[2], weight[2], 1],
            origins: [3, 5, 7],
            config,
        }
    }
    // Independent scalar geometry: no production Axis, Dense4 or prepared result.
    fn padding(self) -> [usize; 2] {
        match self.config.padding {
            Conv1dPadding::Explicit(padding) => padding,
            Conv1dPadding::Causal => [(self.weight[2] - 1) * self.config.dilation, 0],
        }
    }
    fn output_shape(self) -> [usize; 3] {
        let effective = (self.weight[2] - 1) * self.config.dilation + 1;
        let [left, right] = self.padding();
        let padded = self.source[2] + left + right;
        let length = if padded < effective {
            0
        } else {
            (padded - effective) / self.config.stride + 1
        };
        [self.source[0], self.weight[0], length]
    }
    fn output_len(self) -> usize {
        self.output_shape().into_iter().product()
    }
    fn empty_inputs(self) -> bool {
        self.output_len() == 0 || self.weight[1] == 0 || self.source[2] == 0
    }
    fn products(self) -> u64 {
        let mut valid_taps = 0u64;
        for x in 0..self.output_shape()[2] {
            for k in 0..self.weight[2] {
                let at = x as i128 * self.config.stride as i128 + k as i128 * self.config.dilation as i128
                    - self.padding()[0] as i128;
                valid_taps += u64::from(0 <= at && at < self.source[2] as i128);
            }
        }
        self.source[0] as u64 * self.weight[0] as u64 * self.weight[1] as u64 * valid_taps
    }
}

fn span(shape: [usize; 3], strides: [usize; 3]) -> usize {
    if shape.contains(&0) {
        return 0;
    }
    1 + shape
        .into_iter()
        .zip(strides)
        .map(|(n, stride)| (n - 1) * stride)
        .sum::<usize>()
}

fn input_buffer<T: Sample>(
    shape: [usize; 3],
    strides: [usize; 3],
    origin: usize,
    value: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let mut data = vec![T::poison(); origin + span(shape, strides) + SUFFIX];
    for a in 0..shape[0] {
        for b in 0..shape[1] {
            for c in 0..shape[2] {
                let logical = (a * shape[1] + b) * shape[2] + c;
                let physical = origin + a * strides[0] + b * strides[1] + c * strides[2];
                data[physical] = value(logical, physical);
            }
        }
    }
    data
}

// Positive dyadics make every product and partial sum exact in F32. Decode the
// stored operands, recover small integer numerators, and accumulate only i64.
// The loop deliberately does not call either kernel or its arithmetic helpers.
fn exact_oracle<T: Sample>(g: Geometry, source: &[T], weight: &[T]) -> Vec<T> {
    let [batches, channels, length] = g.output_shape();
    let mut expected = Vec::with_capacity(g.output_len());
    let mut products = 0u64;
    for b in 0..batches {
        for o in 0..channels {
            let group = o / (channels / g.config.groups);
            for x in 0..length {
                let mut numerator = 0i64;
                for k in 0..g.weight[2] {
                    let at = x as i128 * g.config.stride as i128 + k as i128 * g.config.dilation as i128
                        - g.padding()[0] as i128;
                    if at < 0 || at >= g.source[2] as i128 {
                        continue;
                    }
                    for c in 0..g.weight[1] {
                        let si = g.origins[0]
                            + b * g.source_strides[0]
                            + (group * g.weight[1] + c) * g.source_strides[1]
                            + at as usize * g.source_strides[2];
                        let wi =
                            g.origins[1] + o * g.weight_strides[0] + c * g.weight_strides[1] + k * g.weight_strides[2];
                        let sx = source[si].decode() * 8.0;
                        let sw = weight[wi].decode() * 8.0;
                        assert!((1.0..=19.0).contains(&sx) && sx.fract() == 0.0);
                        assert!((1.0..=17.0).contains(&sw) && sw.fract() == 0.0);
                        numerator += sx as i64 * sw as i64;
                        products += 1;
                    }
                }
                assert!(
                    (0..(1i64 << 24)).contains(&numerator),
                    "{}: inexact oracle bound",
                    g.name
                );
                expected.push(T::encode(numerator as f32 / 64.0));
            }
        }
    }
    assert_eq!(products, g.products(), "{}: independent useful-product count", g.name);
    expected
}

enum Expectation<T> {
    Exact(Vec<T>),
    TapOrder,
    SplitOrFused,
    ZeroSign,
}

struct Fixture<T> {
    geometry: Geometry,
    direct: PreparedConv1d,
    lifted: PreparedConv2d,
    source: Vec<T>,
    weight: Vec<T>,
    poison: Vec<T>,
    expected: Expectation<T>,
}
impl<T: Sample> Fixture<T> {
    fn new(g: Geometry, source: Vec<T>, weight: Vec<T>, expected: Expectation<T>) -> Self {
        let sl = DynLayout::strided(&g.source, &g.source_strides).unwrap();
        let wl = DynLayout::strided(&g.weight, &g.weight_strides).unwrap();
        assert_eq!(sl.span_elements(), span(g.source, g.source_strides));
        assert_eq!(wl.span_elements(), span(g.weight, g.weight_strides));
        assert_eq!(source.len(), g.origins[0] + sl.span_elements() + SUFFIX);
        assert_eq!(weight.len(), g.origins[1] + wl.span_elements() + SUFFIX);
        let direct = PreparedConv1d::new(&sl, &wl, g.config).unwrap();
        assert_eq!(direct.padding(), g.padding(), "{}: independent padding", g.name);
        let sl2 = DynLayout::strided(
            &[g.source[0], g.source[1], 1, g.source[2]],
            &[g.source_strides[0], g.source_strides[1], 0, g.source_strides[2]],
        )
        .unwrap();
        let wl2 = DynLayout::strided(
            &[g.weight[0], g.weight[1], 1, g.weight[2]],
            &[g.weight_strides[0], g.weight_strides[1], 0, g.weight_strides[2]],
        )
        .unwrap();
        assert_eq!(sl.span_elements(), sl2.span_elements());
        assert_eq!(wl.span_elements(), wl2.span_elements());
        let lifted = PreparedConv2d::new(
            &sl2,
            &wl2,
            Conv2dConfig {
                stride: [1, g.config.stride],
                dilation: [1, g.config.dilation],
                padding: [[0, 0], direct.padding()],
                groups: g.config.groups,
            },
        )
        .unwrap();
        let shape = g.output_shape();
        assert!(
            direct.output_layout().dims().eq(shape),
            "{}: direct output shape",
            g.name
        );
        assert!(
            lifted.output_layout().dims().eq([shape[0], shape[1], 1, shape[2]]),
            "{}: lifted output shape",
            g.name
        );
        assert_eq!(direct.output_layout().numel(), g.output_len());
        assert_eq!(lifted.output_layout().numel(), g.output_len());
        assert_eq!(direct.output_layout().span_elements(), g.output_len());
        assert_eq!(lifted.output_layout().span_elements(), g.output_len());
        if let Expectation::Exact(values) = &expected {
            assert_eq!(values.len(), g.output_len());
        }
        Self {
            geometry: g,
            direct,
            lifted,
            source,
            weight,
            poison: vec![T::poison(); g.origins[2] + g.output_len() + SUFFIX],
            expected,
        }
    }
    fn dyadic(g: Geometry) -> Self {
        // Values depend on physical addresses, so legal aliases agree. Holes
        // remain poisoned and must stay unchanged after every checked launch.
        let source = input_buffer(g.source, g.source_strides, g.origins[0], |_, i| {
            T::encode((((17 * i + 3) % 19) + 1) as f32 / 8.0)
        });
        let weight = input_buffer(g.weight, g.weight_strides, g.origins[1], |_, i| {
            T::encode((((11 * i + 5) % 17) + 1) as f32 / 8.0)
        });
        let expected = exact_oracle(g, &source, &weight);
        Self::new(g, source, weight, Expectation::Exact(expected))
    }
    fn literal(g: Geometry, x: &[f32], w: &[f32], expected: Expectation<T>) -> Self {
        assert_eq!(x.len(), g.source.into_iter().product::<usize>());
        assert_eq!(w.len(), g.weight.into_iter().product::<usize>());
        let source = input_buffer(g.source, g.source_strides, g.origins[0], |i, _| T::encode(x[i]));
        let weight = input_buffer(g.weight, g.weight_strides, g.origins[1], |i, _| T::encode(w[i]));
        Self::new(g, source, weight, expected)
    }
    fn bind(&self, source: *const T, weight: *const T, output: *mut T) -> (Conv1dArgs<T>, Conv2dArgs<T>) {
        let g = self.geometry;
        // Empty-output binds all nulls. Empty contractions bind both input
        // nulls, including the nonempty weight of the empty-spatial control.
        let (source, weight) = if g.empty_inputs() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (source.wrapping_add(g.origins[0]), weight.wrapping_add(g.origins[1]))
        };
        let output = if g.output_len() == 0 {
            std::ptr::null_mut()
        } else {
            output.wrapping_add(g.origins[2])
        };
        let direct = self.direct.bind(source, weight, output);
        let lifted = self.lifted.bind(source, weight, output);
        let ss = if g.source.contains(&0) {
            [0; 3]
        } else {
            g.source_strides.map(|n| n as u64)
        };
        let ws = if g.weight.contains(&0) {
            [0; 3]
        } else {
            g.weight_strides.map(|n| n as u64)
        };
        assert_eq!(direct.source_strides, ss);
        assert_eq!(direct.weight_strides, ws);
        assert_eq!(lifted.source_strides, [ss[0], ss[1], 0, ss[2]]);
        assert_eq!(lifted.weight_strides, [ws[0], ws[1], 0, ws[2]]);
        (direct, lifted)
    }
    fn verify(&self, path: &str, source: &[T], weight: &[T], output: &[T]) -> Vec<u32> {
        let label = format!("{}/{}/{path}", self.geometry.name, T::NAME);
        assert_bits(&format!("{label}/source"), source, &self.source);
        assert_bits(&format!("{label}/weight"), weight, &self.weight);
        assert_eq!(output.len(), self.poison.len(), "{label}: output allocation length");
        let start = self.geometry.origins[2];
        let end = start + self.geometry.output_len();
        assert_bits(
            &format!("{label}/output-prefix"),
            &output[..start],
            &self.poison[..start],
        );
        assert_bits(&format!("{label}/output-suffix"), &output[end..], &self.poison[end..]);
        let actual = &output[start..end];
        match &self.expected {
            Expectation::Exact(wanted) => assert_bits(&format!("{label}/exact-oracle"), actual, wanted),
            Expectation::TapOrder => {
                assert_eq!(actual.len(), 1);
                // 1 is the sequential tap/channel result; 2 is a channel-major
                // result. This diagnostic does not assert a strict evaluation
                // order for a selected non-strict artifact.
                assert!(actual[0].decode().is_finite(), "{label}: nonfinite order probe");
                println!(
                    "CONV_LIFT_POLICY {label} probe=tap-order value={:?} bits={:#010x}",
                    actual[0].decode(),
                    actual[0].bits()
                );
            }
            Expectation::SplitOrFused => {
                assert_eq!(actual.len(), 1);
                let value = actual[0].decode();
                let fused = f32::from_bits(0xa880_0000); // -2^-46
                assert!(
                    value == 0.0 || value.to_bits() == fused.to_bits(),
                    "{label}: unexpected split/contraction result {value:?}"
                );
                let variant = if value == 0.0 {
                    if value.is_sign_negative() {
                        "negative-zero"
                    } else {
                        "positive-zero"
                    }
                } else {
                    "fused-minus-2^-46"
                };
                println!(
                    "CONV_LIFT_POLICY {label} probe=split-or-fused variant={variant} value={value:?} bits={:#010x}",
                    actual[0].bits()
                );
            }
            Expectation::ZeroSign => {
                assert_eq!(actual.len(), 1);
                assert!(actual[0].decode() == 0.0, "{label}: expected a zero");
                println!(
                    "CONV_LIFT_POLICY {label} probe=zero-sign negative={} bits={:#010x}",
                    actual[0].decode().is_sign_negative(),
                    actual[0].bits()
                );
            }
        }
        actual.iter().map(|value| value.bits()).collect()
    }
}

fn assert_bits<T: Sample>(label: &str, actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len(), "{label}: allocation or output length");
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a.bits() != b.bits()) {
        panic!(
            "{label}: element {i}, actual={:?}/{:#010x}, expected={:?}/{:#010x}",
            actual[i].decode(),
            actual[i].bits(),
            expected[i].decode(),
            expected[i].bits()
        );
    }
}
fn assert_paired(label: &str, direct: &[u32], lifted: &[u32]) {
    assert_eq!(direct.len(), lifted.len(), "{label}: paired output length");
    if let Some(i) = direct.iter().zip(lifted).position(|(a, b)| a != b) {
        let mismatches = direct.iter().zip(lifted).filter(|(a, b)| a != b).count();
        panic!(
            "{label}: same-backend lift hypothesis failed: {mismatches} bit mismatches; first at {i}, direct={:#010x}, lifted={:#010x}; a permitted policy-probe difference is not itself a production defect",
            direct[i], lifted[i]
        );
    }
}

fn common_controls<T: Sample>() -> Vec<Fixture<T>> {
    let grouped = Geometry {
        name: "grouped_strided_origins",
        source: [2, 4, 5],
        weight: [6, 2, 2],
        source_strides: [211, 1, 6],
        weight_strides: [1, 71, 5],
        origins: [3, 5, 7],
        config: Conv1dConfig {
            groups: 2,
            stride: 2,
            dilation: 2,
            padding: Conv1dPadding::Explicit([1, 1]),
        },
    };
    assert_eq!(grouped.output_shape(), [2, 6, 3]);
    assert_eq!(span(grouped.source, grouped.source_strides), 239);
    assert_eq!(span(grouped.weight, grouped.weight_strides), 82);
    let empty_output = Geometry::dense("empty_output", [1, 1, 2], [1, 1, 3], Conv1dConfig::default());
    let empty_channels = Geometry::dense("empty_channels", [2, 0, 5], [3, 0, 2], Conv1dConfig::default());
    let empty_spatial = Geometry::dense(
        "empty_spatial",
        [3, 1, 0],
        [1, 1, 2],
        Conv1dConfig {
            padding: Conv1dPadding::Explicit([1, 1]),
            ..Default::default()
        },
    );
    assert_eq!(empty_output.output_shape(), [1, 1, 0]);
    assert_eq!(empty_channels.output_shape(), [2, 3, 4]);
    assert_eq!(empty_spatial.output_shape(), [3, 1, 1]);
    vec![
        Fixture::dyadic(grouped),
        Fixture::literal(
            Geometry::dense("tap_channel_order", [1, 2, 2], [1, 2, 2], Conv1dConfig::default()),
            &[16_777_216.0, -16_777_216.0, 1.0, 1.0],
            &[1.0; 4],
            Expectation::TapOrder,
        ),
        Fixture::literal(
            Geometry::dense(
                "skipped_nonfinite_padding",
                [1, 1, 1],
                [1, 1, 3],
                Conv1dConfig {
                    padding: Conv1dPadding::Causal,
                    ..Default::default()
                },
            ),
            &[2.0],
            &[f32::NAN, f32::INFINITY, 3.0],
            Expectation::Exact(vec![T::encode(6.0)]),
        ),
        Fixture::literal(
            Geometry::dense("signed_zero", [1, 1, 1], [1, 1, 1], Conv1dConfig::default()),
            &[-0.0],
            &[1.0],
            Expectation::ZeroSign,
        ),
        Fixture::literal(empty_output, &[2.0, 3.0], &[1.0; 3], Expectation::Exact(Vec::new())),
        Fixture::literal(empty_channels, &[], &[], Expectation::Exact(vec![T::encode(0.0); 24])),
        Fixture::literal(
            empty_spatial,
            &[],
            &[1.0; 2],
            Expectation::Exact(vec![T::encode(0.0); 3]),
        ),
    ]
}
fn f32_controls() -> Vec<Fixture<f32>> {
    let mut cases = common_controls();
    cases.push(Fixture::literal(
        Geometry::dense("split_contraction", [1, 1, 2], [1, 1, 2], Conv1dConfig::default()),
        &[-1.0, f32::from_bits(0x3f80_0001)],
        &[1.0, f32::from_bits(0x3f7f_fffe)],
        Expectation::SplitOrFused,
    ));
    cases
}
fn bf16_controls() -> Vec<Fixture<BF16>> {
    let mut cases = common_controls();
    cases.push(Fixture::literal(
        Geometry::dense("bf16_f32_accumulation", [1, 1, 3], [1, 1, 3], Conv1dConfig::default()),
        &[256.0, 1.0, -256.0],
        &[1.0; 3],
        Expectation::Exact(vec![BF16::from_f32(1.0)]),
    ));
    cases
}

fn cpu_case<T: Sample>(fixture: &Fixture<T>)
where
    Conv1dArgs<T>: clumsy_compute::Entry,
    Conv2dArgs<T>: clumsy_compute::Entry,
{
    let source = fixture.source.clone();
    let weight = fixture.weight.clone();
    let mut output = fixture.poison.clone();
    let mut direct_snapshot = Vec::new();
    for lifted in [false, true] {
        output.copy_from_slice(&fixture.poison);
        let (direct_args, lifted_args) = fixture.bind(source.as_ptr(), weight.as_ptr(), output.as_mut_ptr());
        // SAFETY: checked preparation and retained aligned Vec<T> storage satisfy each
        // CPU entry. The empty controls exercise its explicit null contract.
        unsafe {
            if lifted {
                <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(lifted_args);
            } else {
                <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(direct_args);
            }
        }
        let actual = fixture.verify(
            if lifted { "cpu/lifted" } else { "cpu/direct" },
            &source,
            &weight,
            &output,
        );
        if lifted {
            assert_paired(fixture.geometry.name, &direct_snapshot, &actual);
        } else {
            direct_snapshot = actual;
        }
    }
}
#[test]
fn cpu_conv_lift_contract() {
    let f32_cases = f32_controls();
    let bf16_cases = bf16_controls();
    assert_eq!(f32_cases.len() + bf16_cases.len(), 16);
    for fixture in &f32_cases {
        cpu_case(fixture);
    }
    for fixture in &bf16_cases {
        cpu_case(fixture);
    }
    println!("CONV_LIFT_PASS backend=cpu controls=16");
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod native {
    use super::*;
    use anyhow::{
        Context,
        Result,
        ensure,
    };
    use clumsy_compute::launch::LaunchDecision;
    use clumsy_gpu_driver::{
        Buffer,
        Device,
        Event,
        Stream,
    };
    use clumsy_kernels::{
        Entry,
        Image,
        Modules,
        NativeLoader,
        Target,
    };
    use std::{
        path::Path,
        rc::Rc,
    };

    trait TestBackend: NativeLoader {
        fn image_target(modules: &Modules<Self>) -> Target;
    }
    #[cfg(feature = "cuda")]
    impl TestBackend for clumsy_gpu_driver::Cuda {
        fn image_target(modules: &Modules<Self>) -> Target {
            let (major, minor) = modules.gpu().compute_capability;
            Target::Sm(major * 10 + minor)
        }
    }
    #[cfg(feature = "hip")]
    impl TestBackend for clumsy_gpu_driver::Hip {
        fn image_target(modules: &Modules<Self>) -> Target {
            Target::Gfx(modules.gfx().to_owned().into())
        }
    }

    struct Entries<B: NativeLoader, T> {
        direct: Entry<B, Conv1dArgs<T>>,
        lifted: Entry<B, Conv2dArgs<T>>,
    }
    struct Storage<B: NativeLoader, T: Sample> {
        source: Buffer<B, T>,
        weight: Buffer<B, T>,
        output: Buffer<B, T>,
    }
    enum TimingStatus {
        Complete,
        Partial,
        Unresolved,
    }
    struct Runner<B: TestBackend> {
        modules: Modules<B>,
        stream: Rc<Stream<B>>,
        timing: bool,
        checked: usize,
        complete: usize,
        partial: usize,
        unresolved: usize,
    }
    impl<B: TestBackend> Runner<B> {
        fn new(directory: &Path) -> Result<Self> {
            let device = Device::<B>::new(0)?;
            let stream = device.new_stream()?;
            let images = Image::from_directory(directory)?;
            let supplied = images
                .iter()
                .filter(|image| image.module().as_ref() == "conv")
                .filter_map(Image::target)
                .cloned()
                .collect::<Vec<_>>();
            let modules = Modules::with_images(device, images)?;
            let target = B::image_target(&modules);
            ensure!(
                supplied.iter().filter(|t| **t == target).count() == 1,
                "require exactly one supplied conv image for {target} in {}",
                directory.display()
            );
            println!(
                "CONV_LIFT_IMAGE directory={} family=conv target={target}",
                directory.display()
            );
            println!(
                "CONV_LIFT_DEVICE ordinal={} {:?}",
                stream.context().ordinal(),
                modules.gpu()
            );
            println!(
                "CONV_LIFT_POLICY comparison=same-backend/same-image controls=non-strict-allowed build-settings=external-image-receipt"
            );
            println!(
                "CONV_LIFT_BOUNDARY warmed-stream-events retained-production-entries includes-plan/enqueue-and-submission-gaps"
            );
            Ok(Self {
                modules,
                stream,
                timing: std::env::var("CLUMSY_CONV_LIFT_TIMING").as_deref() == Ok("1"),
                checked: 0,
                complete: 0,
                partial: 0,
                unresolved: 0,
            })
        }
        fn entries<T: Sample>(&mut self) -> Result<Entries<B, T>>
        where
            Conv1dArgs<T>: clumsy_compute::Entry,
            Conv2dArgs<T>: clumsy_compute::Entry,
        {
            let direct_kernel = <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL;
            let lifted_kernel = <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL;
            let direct = self.modules.resolve(&clumsy_kernels::CONV, &direct_kernel)?;
            let lifted = self.modules.resolve(&clumsy_kernels::CONV, &lifted_kernel)?;
            println!(
                "CONV_LIFT_ENTRIES dtype={} direct={} direct_argument_bytes={} lifted={} lifted_argument_bytes={}",
                T::NAME,
                direct.name(),
                direct_kernel.parameter_size(),
                lifted.name(),
                lifted_kernel.parameter_size()
            );
            println!(
                "CONV_LIFT_EXECUTABLE {:?}",
                self.modules.module_gpu(&clumsy_kernels::CONV)?
            );
            println!(
                "CONV_LIFT_RESOURCES dtype={} direct={:?} lifted={:?}",
                T::NAME,
                self.modules.resources(&clumsy_kernels::CONV, &direct_kernel)?,
                self.modules.resources(&clumsy_kernels::CONV, &lifted_kernel)?
            );
            Ok(Entries { direct, lifted })
        }
        fn case<T: Sample>(&mut self, fixture: Fixture<T>, entries: &Entries<B, T>, benchmark: bool) -> Result<()> {
            let g = fixture.geometry;
            println!(
                "CONV_LIFT_CASE name={} dtype={} source={:?} weight={:?} source_strides={:?} weight_strides={:?} origins={:?} output={:?} config={:?} useful_products={} useful_scalar_ops={} logical_operand_and_output_bytes={}",
                g.name,
                T::NAME,
                g.source,
                g.weight,
                g.source_strides,
                g.weight_strides,
                g.origins,
                g.output_shape(),
                g.config,
                g.products(),
                2 * g.products(),
                (2 * g.products() + g.output_len() as u64) * size_of::<T>() as u64
            );
            let mut storage = Storage {
                source: self.stream.clone_htod(&fixture.source)?,
                weight: self.stream.clone_htod(&fixture.weight)?,
                output: self.stream.clone_htod(&fixture.poison)?,
            };
            let direct = self.checked_launch(&fixture, &mut storage, entries, false, 1)?;
            let lifted = self.checked_launch(&fixture, &mut storage, entries, true, 1)?;
            assert_paired(&format!("{}/{}", g.name, T::NAME), &direct, &lifted);
            if self.timing && benchmark {
                ensure!(
                    g.output_len() != 0 && g.products() != 0,
                    "do not time a Skip or an empty contraction"
                );
                let status = self.time(&fixture, &mut storage, entries)?;
                // Five launches per path, separately reset and checked, so a
                // stale store cannot hide behind the other path's valid output.
                let direct_after = self.checked_launch(&fixture, &mut storage, entries, false, 5)?;
                let lifted_after = self.checked_launch(&fixture, &mut storage, entries, true, 5)?;
                assert_paired(
                    &format!("{}/{}/post-timing", g.name, T::NAME),
                    &direct_after,
                    &lifted_after,
                );
                assert_paired(&format!("{}/{}/repeat", g.name, T::NAME), &direct, &direct_after);
                match status {
                    TimingStatus::Complete => self.complete += 1,
                    TimingStatus::Partial => self.partial += 1,
                    TimingStatus::Unresolved => self.unresolved += 1,
                }
            }
            self.checked += 1;
            Ok(())
        }
        fn checked_launch<T: Sample>(
            &mut self,
            fixture: &Fixture<T>,
            storage: &mut Storage<B, T>,
            entries: &Entries<B, T>,
            lifted: bool,
            iterations: usize,
        ) -> Result<Vec<u32>> {
            ensure!(iterations != 0, "empty correctness batch");
            self.stream.memcpy_htod(&mut storage.output, &fixture.poison)?;
            let (source, source_guard) = storage.source.device_ptr(&self.stream)?;
            let (weight, weight_guard) = storage.weight.device_ptr(&self.stream)?;
            let (output, output_guard) = storage.output.device_ptr_mut(&self.stream)?;
            let (direct_args, lifted_args) = fixture.bind(source as *const T, weight as *const T, output as *mut T);
            let plan = if lifted {
                self.modules.plan_resolved(&entries.lifted, &lifted_args, &())?
            } else {
                self.modules.plan_resolved(&entries.direct, &direct_args, &())?
            };
            ensure!(
                matches!(plan, LaunchDecision::Skip) == (fixture.geometry.output_len() == 0),
                "{}: wrong empty-work plan",
                fixture.geometry.name
            );
            let path = if lifted { "lifted" } else { "direct" };
            println!(
                "CONV_LIFT_PLAN name={} dtype={} path={path} check_launches={iterations} plan={plan:?}",
                fixture.geometry.name,
                T::NAME
            );
            for _ in 0..iterations {
                // SAFETY: same checked metadata and origins for both retained entries.
                // Read/write access guards cover enqueue; buffers cover completion.
                unsafe {
                    if lifted {
                        self.modules
                            .launch_resolved(&self.stream, &entries.lifted, &lifted_args, &())?;
                    } else {
                        self.modules
                            .launch_resolved(&self.stream, &entries.direct, &direct_args, &())?;
                    }
                }
            }
            drop((source_guard, weight_guard, output_guard));
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            let mut actual_source = vec![T::poison(); fixture.source.len()];
            let mut actual_weight = vec![T::poison(); fixture.weight.len()];
            let mut actual_output = vec![T::poison(); fixture.poison.len()];
            self.stream.memcpy_dtoh(&storage.source, &mut actual_source)?;
            self.stream.memcpy_dtoh(&storage.weight, &mut actual_weight)?;
            self.stream.memcpy_dtoh(&storage.output, &mut actual_output)?;
            self.stream.context().check_err()?;
            Ok(fixture.verify(path, &actual_source, &actual_weight, &actual_output))
        }
        fn time<T: Sample>(
            &mut self,
            fixture: &Fixture<T>,
            storage: &mut Storage<B, T>,
            entries: &Entries<B, T>,
        ) -> Result<TimingStatus> {
            let (source, source_guard) = storage.source.device_ptr(&self.stream)?;
            let (weight, weight_guard) = storage.weight.device_ptr(&self.stream)?;
            let (output, output_guard) = storage.output.device_ptr_mut(&self.stream)?;
            let args = fixture.bind(source as *const T, weight as *const T, output as *mut T);
            // Retain all guards through warmup, pilots, calibration and samples.
            let result = self.measure(fixture, entries, &args);
            drop((source_guard, weight_guard, output_guard));
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            result
        }
        fn pair<T: Sample>(
            &mut self,
            entries: &Entries<B, T>,
            args: &(Conv1dArgs<T>, Conv2dArgs<T>),
            events: &mut [Event<B>; 2],
            iterations: usize,
            reverse: bool,
        ) -> Result<[f32; 2]> {
            if reverse {
                let lifted = batch_ms(
                    &mut self.modules,
                    &self.stream,
                    &entries.lifted,
                    &args.1,
                    events,
                    iterations,
                )?;
                let direct = batch_ms(
                    &mut self.modules,
                    &self.stream,
                    &entries.direct,
                    &args.0,
                    events,
                    iterations,
                )?;
                Ok([direct, lifted])
            } else {
                let direct = batch_ms(
                    &mut self.modules,
                    &self.stream,
                    &entries.direct,
                    &args.0,
                    events,
                    iterations,
                )?;
                let lifted = batch_ms(
                    &mut self.modules,
                    &self.stream,
                    &entries.lifted,
                    &args.1,
                    events,
                    iterations,
                )?;
                Ok([direct, lifted])
            }
        }
        fn measure<T: Sample>(
            &mut self,
            fixture: &Fixture<T>,
            entries: &Entries<B, T>,
            args: &(Conv1dArgs<T>, Conv2dArgs<T>),
        ) -> Result<TimingStatus> {
            let name = fixture.geometry.name;
            for _ in 0..3 {
                // SAFETY: time retains the checked fixture allocations and their
                // access guards through every warmup and measured enqueue.
                unsafe {
                    self.modules
                        .launch_resolved(&self.stream, &entries.direct, &args.0, &())?;
                    self.modules
                        .launch_resolved(&self.stream, &entries.lifted, &args.1, &())?;
                }
            }
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            let mut events = [
                self.stream.context().timing_event()?,
                self.stream.context().timing_event()?,
            ];
            let mut pilot_n = 1;
            let mut pilot = self.pair(entries, args, &mut events, pilot_n, false)?;
            if pilot.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Ok(unresolved(name, T::NAME, "pilot-invalid", pilot_n, 0));
            }
            if pilot.contains(&0.0) {
                pilot_n = 8;
                pilot = self.pair(entries, args, &mut events, pilot_n, true)?;
            }
            if !positive(&pilot) {
                return Ok(unresolved(name, T::NAME, "pilot-unresolved", pilot_n, 0));
            }
            let slower_us = f64::from(pilot[0].max(pilot[1])) * 1000.0 / pilot_n as f64;
            let mut n = ((2000.0 / slower_us).ceil() as usize).clamp(1, 128);
            let product_cap = (250_000_000 / fixture.geometry.products()).clamp(1, 128) as usize;
            n = n.min(product_cap);
            let calibration = self.pair(entries, args, &mut events, n, false)?;
            if !positive(&calibration) {
                return Ok(unresolved(name, T::NAME, "calibration-invalid", n, 0));
            }
            let slower_ms = f64::from(calibration[0].max(calibration[1]));
            if slower_ms > 4.0 {
                n = ((n as f64 * 2.0 / slower_ms).floor() as usize).clamp(1, n);
            }
            println!(
                "CONV_LIFT_BATCH name={name} dtype={} pilot_launches={pilot_n} pilot_direct_ms={:.6} pilot_lifted_ms={:.6} calibration_direct_ms={:.6} calibration_lifted_ms={:.6} final_launches={n} product_cap={product_cap}",
                T::NAME,
                pilot[0],
                pilot[1],
                calibration[0],
                calibration[1]
            );
            let mut pairs = Vec::with_capacity(10);
            let mut sampled_ms = 0.0f64;
            for i in 0..10 {
                let times = self.pair(entries, args, &mut events, n, i % 2 == 1)?;
                if !positive(&times) {
                    print_pairs(name, T::NAME, n, &pairs);
                    return Ok(unresolved(name, T::NAME, "sample-invalid", n, pairs.len()));
                }
                let direct_us = f64::from(times[0]) * 1000.0 / n as f64;
                let lifted_us = f64::from(times[1]) * 1000.0 / n as f64;
                pairs.push([direct_us, lifted_us, lifted_us / direct_us]);
                sampled_ms += f64::from(times[0]) + f64::from(times[1]);
                // Stop only after an even number of complete pairs, preserving
                // balanced AB/BA order in a budget-limited partial row as well.
                if pairs.len() >= 4 && pairs.len() < 10 && pairs.len().is_multiple_of(2) && sampled_ms > 500.0 {
                    print_pairs(name, T::NAME, n, &pairs);
                    println!(
                        "CONV_LIFT_TIMING name={name} dtype={} status=partial reason=500ms-sample-budget n={n} pairs={} sampled_ms={sampled_ms:.6} stable_comparison=false",
                        T::NAME,
                        pairs.len()
                    );
                    return Ok(TimingStatus::Partial);
                }
            }
            print_pairs(name, T::NAME, n, &pairs);
            let direct = quartiles(pairs.iter().map(|p| p[0]).collect());
            let lifted = quartiles(pairs.iter().map(|p| p[1]).collect());
            let mut ratios = pairs.iter().map(|p| p[2]).collect::<Vec<_>>();
            ratios.sort_by(f64::total_cmp);
            println!(
                "CONV_LIFT_TIMING name={name} dtype={} status=complete n={n} pairs=10 direct_p25_us={:.6} direct_median_us={:.6} direct_p75_us={:.6} lifted_p25_us={:.6} lifted_median_us={:.6} lifted_p75_us={:.6} paired_ratio_median={:.6} paired_ratio_min={:.6} paired_ratio_max={:.6} useful_products={} useful_scalar_ops={}",
                T::NAME,
                direct[0],
                direct[1],
                direct[2],
                lifted[0],
                lifted[1],
                lifted[2],
                (ratios[4] + ratios[5]) / 2.0,
                ratios[0],
                ratios[9],
                fixture.geometry.products(),
                2 * fixture.geometry.products()
            );
            Ok(TimingStatus::Complete)
        }
    }

    fn batch_ms<B: NativeLoader, A>(
        modules: &mut Modules<B>,
        stream: &Rc<Stream<B>>,
        entry: &Entry<B, A>,
        args: &A,
        events: &mut [Event<B>; 2],
        iterations: usize,
    ) -> Result<f32> {
        ensure!(iterations != 0, "empty timed batch");
        events[0].record(stream)?;
        for _ in 0..iterations {
            // SAFETY: the caller retains checked metadata, typed allocations and access guards.
            unsafe {
                modules.launch_resolved(stream, entry, args, &())?;
            }
        }
        events[1].record(stream)?;
        Ok(events[0].elapsed_ms(&events[1])?)
    }
    fn positive(times: &[f32; 2]) -> bool {
        times.iter().all(|v| v.is_finite() && *v > 0.0)
    }
    fn unresolved(name: &str, dtype: &str, reason: &str, n: usize, pairs: usize) -> TimingStatus {
        println!("CONV_LIFT_TIMING name={name} dtype={dtype} status=unresolved reason={reason} n={n} pairs={pairs}");
        TimingStatus::Unresolved
    }
    fn print_pairs(name: &str, dtype: &str, n: usize, pairs: &[[f64; 3]]) {
        for (i, p) in pairs.iter().enumerate() {
            let order = if i.is_multiple_of(2) {
                "direct/lifted"
            } else {
                "lifted/direct"
            };
            println!(
                "CONV_LIFT_SAMPLE name={name} dtype={dtype} pair={i} order={order} n={n} direct_us={:.6} lifted_us={:.6} ratio={:.6}",
                p[0], p[1], p[2]
            );
        }
    }
    fn quartiles(mut values: Vec<f64>) -> [f64; 3] {
        assert_eq!(values.len(), 10);
        values.sort_by(f64::total_cmp);
        [values[2], (values[4] + values[5]) / 2.0, values[7]]
    }

    #[derive(Clone, Copy)]
    struct TimedCase {
        name: &'static str,
        source: [usize; 3],
        weight: [usize; 3],
        groups: usize,
        dilation: usize,
        causal: bool,
        length: usize,
        products: u64,
    }
    impl TimedCase {
        fn fixture<T: Sample>(self) -> Fixture<T> {
            let mut g = Geometry::dense(
                self.name,
                self.source,
                self.weight,
                Conv1dConfig {
                    stride: 1,
                    dilation: self.dilation,
                    groups: self.groups,
                    padding: if self.causal {
                        Conv1dPadding::Causal
                    } else {
                        Conv1dPadding::Explicit([0, 0])
                    },
                },
            );
            g.origins = [16, 32, 16];
            assert_eq!(g.output_shape(), [self.source[0], self.weight[0], self.length]);
            assert_eq!(
                g.products(),
                self.products,
                "{}: recorded useful-product count",
                self.name
            );
            let fixture = Fixture::<T>::dyadic(g);
            if let Expectation::Exact(values) = &fixture.expected {
                assert!(
                    values.iter().all(|v| v.decode() > 0.0),
                    "{}: timing fixture must avoid zero-sign ambiguity",
                    self.name
                );
            }
            fixture
        }
    }
    // Speaker widths follow qwen3_tts/speaker/config.rs and speaker/layers.rs;
    // sequence lengths are bounded synthetic inputs, not workload frequencies.
    // Reflection is already materialized outside both paths. Six cases x two
    // dtypes precede four F32 screens using tests/qwen3_tts_codec.rs fixture
    // widths and the codec dilation/length roles, not stock codec weights.
    const SPEAKER: [TimedCase; 6] = [
        TimedCase {
            name: "speaker_first",
            source: [1, 128, 132],
            weight: [512, 128, 5],
            groups: 1,
            dilation: 1,
            causal: false,
            length: 128,
            products: 41_943_040,
        },
        TimedCase {
            name: "speaker_split",
            source: [1, 64, 132],
            weight: [64, 64, 3],
            groups: 1,
            dilation: 2,
            causal: false,
            length: 128,
            products: 1_572_864,
        },
        TimedCase {
            name: "speaker_split_d4",
            source: [1, 64, 136],
            weight: [64, 64, 3],
            groups: 1,
            dilation: 4,
            causal: false,
            length: 128,
            products: 1_572_864,
        },
        TimedCase {
            name: "speaker_pointwise",
            source: [1, 512, 128],
            weight: [512, 512, 1],
            groups: 1,
            dilation: 1,
            causal: false,
            length: 128,
            products: 33_554_432,
        },
        TimedCase {
            name: "speaker_aggregate",
            source: [1, 1536, 16],
            weight: [1536, 1536, 1],
            groups: 1,
            dilation: 1,
            causal: false,
            length: 16,
            products: 37_748_736,
        },
        TimedCase {
            name: "speaker_pooled",
            source: [1, 3072, 1],
            weight: [1024, 3072, 1],
            groups: 1,
            dilation: 1,
            causal: false,
            length: 1,
            products: 3_145_728,
        },
    ];
    const CODEC: [TimedCase; 4] = [
        TimedCase {
            name: "codec_depthwise_fixture",
            source: [1, 32, 16],
            weight: [32, 1, 7],
            groups: 32,
            dilation: 1,
            causal: true,
            length: 16,
            products: 2_912,
        },
        TimedCase {
            name: "codec_dense_d9_fixture",
            source: [1, 16, 128],
            weight: [16, 16, 7],
            groups: 1,
            dilation: 9,
            causal: true,
            length: 128,
            products: 180_992,
        },
        TimedCase {
            name: "codec_late_d9_fixture",
            source: [1, 2, 7680],
            weight: [2, 2, 7],
            groups: 1,
            dilation: 9,
            causal: true,
            length: 7680,
            products: 214_284,
        },
        TimedCase {
            name: "codec_final_fixture",
            source: [1, 2, 7680],
            weight: [1, 2, 7],
            groups: 1,
            dilation: 1,
            causal: true,
            length: 7680,
            products: 107_478,
        },
    ];

    fn run<B: TestBackend>() -> Result<()> {
        let directory = std::env::var_os("CLUMSY_KERNEL_IMAGES")
            .context("set CLUMSY_KERNEL_IMAGES to the selected conv image directory")?;
        let mut runner = Runner::<B>::new(Path::new(&directory))?;
        let f32_entries = runner.entries::<f32>()?;
        let bf16_entries = runner.entries::<BF16>()?;
        for fixture in f32_controls() {
            runner.case(fixture, &f32_entries, false)?;
        }
        for fixture in bf16_controls() {
            runner.case(fixture, &bf16_entries, false)?;
        }
        ensure!(runner.checked == 16, "tiny-control count changed");
        for case in SPEAKER {
            runner.case(case.fixture::<f32>(), &f32_entries, true)?;
            runner.case(case.fixture::<BF16>(), &bf16_entries, true)?;
        }
        for case in CODEC {
            runner.case(case.fixture::<f32>(), &f32_entries, true)?;
        }
        ensure!(
            runner.checked == 32,
            "expected sixteen controls and sixteen measurement fixtures"
        );
        println!(
            "CONV_LIFT_PASS backend={} checked_pairs={} timing_requested={} timing_complete={} timing_partial={} timing_unresolved={}",
            runner.modules.gpu().backend.key(),
            runner.checked,
            runner.timing,
            runner.complete,
            runner.partial,
            runner.unresolved
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires a supplied CUDA conv image and a CUDA device"]
    #[cfg(feature = "cuda")]
    fn cuda_conv_lift() -> Result<()> {
        run::<clumsy_gpu_driver::Cuda>()
    }
    #[test]
    #[ignore = "requires a supplied HIP conv image and a HIP device"]
    #[cfg(feature = "hip")]
    fn hip_conv_lift() -> Result<()> {
        run::<clumsy_gpu_driver::Hip>()
    }
}
