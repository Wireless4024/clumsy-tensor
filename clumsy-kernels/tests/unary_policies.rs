//! Unary policy contracts against explicitly supplied native images.
//! CLUMSY_KERNEL_IMAGES selects the candidate store; optional
//! CLUMSY_UNARY_REFERENCE_IMAGES requires exact same-device output bits.
//! Optional CLUMSY_UNARY_TEST_ENTRIES selects comma-separated native entry names.
#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    TypedKernel,
    element::packet::Axes,
    launch::LaunchDecision,
    memory::Global,
    ops::{
        Policy,
        Recip,
        Round,
        RoundMode,
    },
    raw_tensor::MapWork,
};
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Modules,
    NativeLoader,
    Target,
};
use clumsy_kernels_unary::{
    UnaryArgs,
    UnaryKernel,
    backward::{
        BackwardArgs,
        BackwardKernel,
        WriteMode,
    },
};
use std::{
    collections::BTreeSet,
    path::Path,
    rc::Rc,
};

struct Fixture {
    name: String,
    len: usize,
    initial: Vec<Vec<u8>>,
    metadata: Vec<u64>,
    expected: Vec<u8>,
    // F64 values permit any NaN payload in the CPU/native semantic oracle.
    // The optional same-device image comparison still checks every bit.
    f64_output: bool,
}
impl Fixture {
    fn check(&self, actual: &[Vec<u8>]) -> Result<()> {
        ensure!(actual.len() == self.initial.len(), "{}: buffer count", self.name);
        for (index, (got, initial)) in actual.iter().zip(&self.initial).enumerate() {
            ensure!(got.len() == initial.len(), "{}: buffer {index} length", self.name);
            if index + 1 != actual.len() {
                ensure!(got == initial, "{}: input buffer {index} was modified", self.name);
            } else if self.f64_output {
                let end = 8 * (self.len + 1);
                ensure!(
                    got[..8] == self.expected[..8] && got[end..] == self.expected[end..],
                    "{}: output guard",
                    self.name
                );
                let got = got[8..end].as_chunks::<8>().0;
                let expected = self.expected[8..end].as_chunks::<8>().0;
                for (at, (got, expected)) in got.iter().zip(expected).enumerate() {
                    let (got, expected) = (f64::from_ne_bytes(*got), f64::from_ne_bytes(*expected));
                    ensure!(
                        if expected.is_nan() {
                            got.is_nan()
                        } else {
                            got.to_bits() == expected.to_bits()
                        },
                        "{}: value {at}: {got:?} != {expected:?}",
                        self.name
                    );
                }
            } else {
                ensure!(got == &self.expected, "{}: identity result or output guard", self.name);
            }
        }
        Ok(())
    }
}
trait Runner {
    fn case<A, W>(
        &mut self,
        fixture: &Fixture,
        kernel: TypedKernel<A, W>,
        work: &W,
        bind: impl Fn(&[usize], usize) -> A,
    ) -> Result<()>;
}

fn pointer<T>(address: usize, len: usize) -> *const T {
    if len == 0 {
        core::ptr::null()
    } else {
        (address as *const T).wrapping_add(1)
    }
}
fn span(len: usize, stride: usize) -> usize {
    if len == 0 { 0 } else { (len - 1) * stride + 1 }
}
fn f64_bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}

fn cases(runner: &mut impl Runner) -> Result<()> {
    const LAYOUTS: [(usize, usize); 4] = [(0, 1), (1, 1), (31, 1), (65, 3)];
    const MODES: [RoundMode; 5] = [
        RoundMode::NearestEven,
        RoundMode::NearestAway,
        RoundMode::TowardZero,
        RoundMode::Up,
        RoundMode::Down,
    ];
    macro_rules! integers {
        ($($ty:ty),+ $(,)?) => {$(
            for mode in MODES {
                for (len, stride) in LAYOUTS {
                    let values: Vec<$ty> = (0..span(len, stride) + 2)
                        .map(|index| [<$ty>::MIN, <$ty>::MAX, 0, 1, 2, 85, !85][index % 7])
                        .collect();
                    let input: Vec<u8> = values.iter().flat_map(|value| value.to_ne_bytes()).collect();
                    let output = vec![0xa5; (len + 2) * size_of::<$ty>()];
                    let mut expected = output.clone();
                    for index in 0..len {
                        let from = (1 + index * stride) * size_of::<$ty>();
                        let to = (1 + index) * size_of::<$ty>();
                        expected[to..to + size_of::<$ty>()].copy_from_slice(&input[from..from + size_of::<$ty>()]);
                    }
                    let fixture = Fixture {
                        name: format!("round/{}/{mode:?}/len={len}/stride={stride}", stringify!($ty)),
                        len,
                        initial: vec![input, output],
                        metadata: if stride == 1 { vec![] } else { vec![len as u64, stride as u64] },
                        expected,
                        f64_output: false,
                    };
                    let kernel = if stride == 1 {
                        <Round as UnaryKernel<$ty>>::CONTIGUOUS
                    } else {
                        <Round as UnaryKernel<$ty>>::STRIDED
                    };
                    runner.case(&fixture, kernel, &MapWork::scalar(len as u64), |addresses, metadata| {
                        let args = UnaryArgs::new(
                            pointer::<$ty>(addresses[0], len),
                            pointer::<$ty>(addresses[1], len).cast_mut(),
                            len,
                            Round(mode),
                        );
                        if stride == 1 { args } else { args.with_strides(metadata as *const u64, 1) }
                    })?;
                }
            }
        )+};
    }
    integers!(u8, i8, u16, i16, u32, i32, u64, i64);

    let inputs = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        0.1,
        7.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_1234),
        f64::from_bits(0xfff8_0000_0000_5678),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0x8000_0000_0000_0001),
    ];
    for policy in [Policy::Full, Policy::Approx] {
        for (len, stride) in LAYOUTS {
            let values: Vec<_> = (0..span(len, stride) + 2)
                .map(|index| inputs[index % inputs.len()])
                .collect();
            let output = vec![0xa5; (len + 2) * 8];
            let mut expected = output.clone();
            for index in 0..len {
                expected[(index + 1) * 8..(index + 2) * 8]
                    .copy_from_slice(&(1.0 / values[1 + index * stride]).to_ne_bytes());
            }
            let fixture = Fixture {
                name: format!("recip/f64/{policy:?}/len={len}/stride={stride}"),
                len,
                initial: vec![f64_bytes(&values), output],
                metadata: if stride == 1 {
                    vec![]
                } else {
                    vec![len as u64, stride as u64]
                },
                expected,
                f64_output: true,
            };
            let kernel = if stride == 1 {
                <Recip as UnaryKernel<f64>>::CONTIGUOUS
            } else {
                <Recip as UnaryKernel<f64>>::STRIDED
            };
            runner.case(&fixture, kernel, &MapWork::scalar(len as u64), |addresses, metadata| {
                let args = UnaryArgs::new(
                    pointer::<f64>(addresses[0], len),
                    pointer::<f64>(addresses[1], len).cast_mut(),
                    len,
                    Recip(policy),
                );
                if stride == 1 {
                    args
                } else {
                    args.with_strides(metadata as *const u64, 1)
                }
            })?;
        }
        for mode in [WriteMode::Overwrite, WriteMode::Add] {
            for (len, strides) in [(0, [1, 1, 1]), (31, [1, 1, 1]), (65, [3, 2, 1])] {
                let x = vec![7.0; span(len, strides[0]) + 2];
                // Saved values deliberately differ from reciprocal(x).
                let saved = [
                    0.0,
                    -0.0,
                    0.5,
                    -1.0,
                    2.0,
                    f64::INFINITY,
                    f64::from_bits(0x7ff8_0000_0000_1234),
                ];
                let gradients = [0.0, -0.0, 0.25, -0.5, 1.0, -2.0, 4.0];
                let y: Vec<_> = (0..span(len, strides[1]) + 2)
                    .map(|index| saved[index % saved.len()])
                    .collect();
                let g: Vec<_> = (0..span(len, strides[2]) + 2)
                    .map(|index| gradients[index % gradients.len()])
                    .collect();
                let mut output = vec![0xa5; (len + 2) * 8];
                for index in 0..len {
                    let initial = if mode == WriteMode::Add {
                        3.0f64
                    } else {
                        f64::from_bits(0x7ff8_0000_0000_abcd)
                    };
                    output[(index + 1) * 8..(index + 2) * 8].copy_from_slice(&initial.to_ne_bytes());
                }
                let mut expected = output.clone();
                for index in 0..len {
                    let y = y[1 + index * strides[1]];
                    let g = g[1 + index * strides[2]];
                    let derivative = -(g * y) * y;
                    let value = if mode == WriteMode::Add {
                        3.0 + derivative
                    } else {
                        derivative
                    };
                    expected[(index + 1) * 8..(index + 2) * 8].copy_from_slice(&value.to_ne_bytes());
                }
                let flat = strides == [1; 3];
                let fixture = Fixture {
                    name: format!("recip/f64/backward/{policy:?}/{mode:?}/len={len}/strides={strides:?}"),
                    len,
                    initial: vec![f64_bytes(&x), f64_bytes(&y), f64_bytes(&g), output],
                    metadata: if flat {
                        vec![]
                    } else {
                        vec![len as u64, strides[0] as u64, strides[1] as u64, strides[2] as u64]
                    },
                    expected,
                    f64_output: true,
                };
                runner.case(
                    &fixture,
                    <Recip as BackwardKernel<f64>>::BACKWARD,
                    &(),
                    |addresses, metadata| BackwardArgs {
                        input: Global::new(pointer::<f64>(addresses[0], len)),
                        output: Global::new(pointer::<f64>(addresses[1], len)),
                        gradient: Global::new(pointer::<f64>(addresses[2], len)),
                        destination: Global::new_mut(pointer::<f64>(addresses[3], len).cast_mut()),
                        axes: if flat {
                            Axes::flat()
                        } else {
                            Axes::external(Global::new(metadata as *const u64), 1)
                        },
                        len: len as u64,
                        parameter: Recip(policy),
                        mode,
                    },
                )?;
            }
        }
    }
    Ok(())
}

struct Cpu;
impl Runner for Cpu {
    fn case<A, W>(
        &mut self,
        fixture: &Fixture,
        kernel: TypedKernel<A, W>,
        _: &W,
        bind: impl Fn(&[usize], usize) -> A,
    ) -> Result<()> {
        // Word-owned storage guarantees alignment for every primitive fixture.
        // Converting each initialized word avoids reading padding or uninitialized bytes.
        let mut buffers: Vec<Vec<u64>> = fixture
            .initial
            .iter()
            .map(|bytes| {
                bytes
                    .chunks(8)
                    .map(|chunk| {
                        let mut word = [0xa5; 8];
                        word[..chunk.len()].copy_from_slice(chunk);
                        u64::from_ne_bytes(word)
                    })
                    .collect()
            })
            .collect();
        let addresses: Vec<_> = buffers.iter_mut().map(|buffer| buffer.as_mut_ptr() as usize).collect();
        let args = bind(&addresses, fixture.metadata.as_ptr() as usize);
        // Buffers are disjoint and naturally aligned, all source extents and
        // metadata are initialized, and output storage includes both guards.
        unsafe { kernel.dispatch(args) };
        let actual: Vec<Vec<u8>> = buffers
            .iter()
            .zip(&fixture.initial)
            .map(|(words, initial)| {
                words
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .take(initial.len())
                    .collect()
            })
            .collect();
        fixture.check(&actual)
    }
}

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
struct Native<B: TestBackend> {
    modules: Modules<B>,
    reference: Option<Modules<B>>,
    stream: Rc<Stream<B>>,
    selected_entries: Option<BTreeSet<String>>,
    exercised_entries: BTreeSet<&'static str>,
    cases: usize,
}
impl<B: TestBackend> Native<B> {
    fn load(device: Rc<Device<B>>, directory: &Path) -> Result<Modules<B>> {
        let mut images = Image::from_directory(directory)?;
        images.retain(|image| image.module().as_ref() == "unary");
        let supplied: Vec<_> = images.iter().filter_map(Image::target).cloned().collect();
        let modules = Modules::with_images(device, images)?;
        let target = B::image_target(&modules);
        ensure!(
            supplied.iter().filter(|image_target| **image_target == target).count() == 1,
            "missing exact unary image for {target} in {}",
            directory.display()
        );
        println!("UNARY_POLICY_IMAGE {} unary {target}", directory.display());
        Ok(modules)
    }
    fn execute<A, W>(
        modules: &mut Modules<B>,
        stream: &Rc<Stream<B>>,
        fixture: &Fixture,
        kernel: &TypedKernel<A, W>,
        work: &W,
        bind: &impl Fn(&[usize], usize) -> A,
    ) -> Result<Vec<u8>> {
        let mut buffers = fixture
            .initial
            .iter()
            .map(|bytes| stream.clone_htod(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let metadata_bytes: Vec<_> = fixture.metadata.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let metadata_bytes = if metadata_bytes.is_empty() {
            vec![0; 8]
        } else {
            metadata_bytes
        };
        let mut metadata = stream.clone_htod(&metadata_bytes)?;
        let guards = buffers
            .iter_mut()
            .map(|buffer| buffer.device_ptr_mut(stream))
            .collect::<Result<Vec<_>, _>>()?;
        let (metadata_pointer, metadata_guard) = metadata.device_ptr_mut(stream)?;
        let addresses: Vec<_> = guards.iter().map(|(pointer, _)| *pointer as usize).collect();
        let args = bind(&addresses, metadata_pointer as usize);
        let entry = modules.resolve(&clumsy_kernels::UNARY, kernel)?;
        let plan = modules.plan_resolved(&entry, &args, work)?;
        ensure!(
            matches!(plan, LaunchDecision::Skip) == (fixture.len == 0),
            "{}: empty-work decision",
            fixture.name
        );
        // Device allocations remain alive through completion. Access guards
        // protect enqueue; the resolved entry supplies its production plan.
        unsafe { modules.launch_resolved(stream, &entry, &args, work)? };
        drop(guards);
        drop(metadata_guard);
        stream.synchronize_raw()?;
        stream.context().check_err()?;
        let mut actual = Vec::with_capacity(buffers.len());
        for (buffer, initial) in buffers.iter().zip(&fixture.initial) {
            let mut bytes = vec![0; initial.len()];
            stream.memcpy_dtoh(buffer, &mut bytes)?;
            actual.push(bytes);
        }
        let mut actual_metadata = vec![0; metadata_bytes.len()];
        stream.memcpy_dtoh(&metadata, &mut actual_metadata)?;
        ensure!(actual_metadata == metadata_bytes, "{}: metadata modified", fixture.name);
        fixture.check(&actual)?;
        Ok(actual.pop().expect("fixture output"))
    }
}
impl<B: TestBackend> Runner for Native<B> {
    fn case<A, W>(
        &mut self,
        fixture: &Fixture,
        kernel: TypedKernel<A, W>,
        work: &W,
        bind: impl Fn(&[usize], usize) -> A,
    ) -> Result<()> {
        let name = kernel.name();
        if self
            .selected_entries
            .as_ref()
            .is_some_and(|entries| !entries.contains(name))
        {
            return Ok(());
        }
        let actual = Self::execute(&mut self.modules, &self.stream, fixture, &kernel, work, &bind)?;
        if let Some(reference) = &mut self.reference {
            let previous = Self::execute(reference, &self.stream, fixture, &kernel, work, &bind)?;
            ensure!(
                actual == previous,
                "{}: same-device image output bits changed",
                fixture.name
            );
        }
        self.exercised_entries.insert(name);
        self.cases += 1;
        println!("UNARY_POLICY_CASE {} entry={}", fixture.name, kernel.name());
        Ok(())
    }
}
fn run_native<B: TestBackend>() -> Result<()> {
    let selected_entries = std::env::var_os("CLUMSY_UNARY_TEST_ENTRIES")
        .map(|entries| -> Result<BTreeSet<String>> {
            let entries = entries
                .to_str()
                .context("CLUMSY_UNARY_TEST_ENTRIES must be valid UTF-8")?
                .split(',')
                .map(str::trim)
                .map(str::to_owned)
                .collect::<BTreeSet<_>>();
            ensure!(
                !entries.contains(""),
                "CLUMSY_UNARY_TEST_ENTRIES must contain nonempty comma-separated entry names"
            );
            Ok(entries)
        })
        .transpose()?;
    let directory = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .context("set CLUMSY_KERNEL_IMAGES to the rebuilt unary image store")?;
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let modules = Native::<B>::load(device.clone(), Path::new(&directory))?;
    let reference = std::env::var_os("CLUMSY_UNARY_REFERENCE_IMAGES")
        .map(|directory| Native::<B>::load(device.clone(), Path::new(&directory)))
        .transpose()?;
    let comparing = reference.is_some();
    println!("UNARY_POLICY_DEVICE {:?}", modules.gpu());
    let mut runner = Native {
        modules,
        reference,
        stream,
        selected_entries,
        exercised_entries: BTreeSet::new(),
        cases: 0,
    };
    cases(&mut runner)?;
    if let Some(entries) = &runner.selected_entries {
        for entry in entries {
            ensure!(
                runner.exercised_entries.contains(entry.as_str()),
                "CLUMSY_UNARY_TEST_ENTRIES contains an unknown or unexercised entry: {entry}"
            );
        }
    }
    ensure!(
        !runner.exercised_entries.is_empty(),
        "no native unary policy entries were exercised"
    );
    println!("UNARY_POLICY_PASS cases={} exact_reference={comparing}", runner.cases);
    Ok(())
}

#[test]
fn cpu_unary_policies() -> Result<()> {
    cases(&mut Cpu)
}
#[test]
#[ignore = "requires a supplied CUDA unary image and a CUDA device"]
#[cfg(feature = "cuda")]
fn cuda_unary_policies() -> Result<()> {
    run_native::<clumsy_gpu_driver::Cuda>()
}
#[test]
#[ignore = "requires a supplied HIP unary image and a HIP device"]
#[cfg(feature = "hip")]
fn hip_unary_policies() -> Result<()> {
    run_native::<clumsy_gpu_driver::Hip>()
}
