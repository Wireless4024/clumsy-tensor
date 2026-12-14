//! Focused native pointwise argument qualification with supplied family images.
//! Set CLUMSY_KERNEL_IMAGES to an image directory. CLUMSY_AXIS_TIMING=1 also
//! reports warmed native-event batches through retained production entries.
#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    DynLayout,
    TypedKernel,
    launch::LaunchDecision,
    ops::{
        Add,
        Fma,
        UAdd,
    },
};
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Module,
    Modules,
    NativeLoader,
    Target,
};
use clumsy_kernels_data::arguments::BoundCopyArgs;
use clumsy_kernels_ternary::{
    WhereArgs,
    WhereKernel,
    fma::{
        FmaArgs,
        FmaKernel,
    },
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    All,
    Mappers,
    Binary,
}
struct Runner<B: TestBackend> {
    modules: Modules<B>,
    stream: Rc<Stream<B>>,
    timing: bool,
    scope: Scope,
}
impl<B: TestBackend> Runner<B> {
    fn new(directory: &Path, scope: Scope) -> Result<Self> {
        let context = Device::<B>::new(0)?;
        let stream = context.new_stream()?;
        let images = Image::from_directory(directory)?;
        let supplied: Vec<_> = images
            .iter()
            .filter_map(|image| Some((image.module().clone(), image.target()?.clone())))
            .collect();
        let modules = Modules::with_images(context, images)?;
        let target = B::image_target(&modules);
        let families: &[&str] = match scope {
            Scope::All => &["unary", "binary", "data", "ternary", "indexing"],
            Scope::Mappers => &["unary", "ternary"],
            Scope::Binary => &["binary"],
        };
        for &family in families {
            ensure!(
                supplied
                    .iter()
                    .filter(|(name, image_target)| name == family && *image_target == target)
                    .count()
                    == 1,
                "missing exact supplied image for {family} {target} in {}",
                directory.display()
            );
            println!("AXIS_IMAGE {} {family} {target}", directory.display());
        }
        println!("AXIS_DEVICE {:?}", modules.gpu());
        Ok(Self {
            modules,
            stream,
            timing: std::env::var("CLUMSY_AXIS_TIMING").as_deref() == Ok("1"),
            scope,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn case<A, W>(
        &mut self,
        name: &str,
        module: &Module,
        work: &W,
        len: usize,
        timed: bool,
        initial: &[Vec<u8>],
        metadata: &[u8],
        expected: &[u8],
        bind: impl Fn(&[usize], usize) -> Result<(TypedKernel<A, W>, A)>,
    ) -> Result<()> {
        let included = match self.scope {
            Scope::All => true,
            Scope::Mappers => name.starts_with("unary/") || name.starts_with("fma/") || name.starts_with("where/"),
            Scope::Binary => name.starts_with("binary/"),
        };
        if !included {
            return Ok(());
        }
        let mut storage = initial
            .iter()
            .map(|bytes| self.stream.clone_htod(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let metadata = if metadata.is_empty() { &[0u8; 8][..] } else { metadata };
        let mut axes = self.stream.clone_htod(metadata)?;
        let phases = if self.timing && timed { 2 } else { 1 };
        for phase in 0..phases {
            let guards = storage
                .iter_mut()
                .map(|buffer| buffer.device_ptr_mut(&self.stream))
                .collect::<Result<Vec<_>, _>>()?;
            let (axes_pointer, axes_guard) = axes.device_ptr_mut(&self.stream)?;
            let addresses: Vec<_> = guards.iter().map(|(address, _)| *address as usize).collect();
            let (kernel, args) = bind(&addresses, axes_pointer as usize)?;
            let entry = self.modules.resolve(module, &kernel)?;
            let plan = self.modules.plan_resolved(&entry, &args, work)?;
            ensure!(
                matches!(plan, LaunchDecision::Skip) == (len == 0),
                "{name}: empty-work decision"
            );
            if phase == 0 {
                println!(
                    "AXIS_CASE {name} entry={} argument_bytes={} plan={plan:?}",
                    entry.name(),
                    kernel.parameter_size()
                );
                unsafe {
                    self.modules.launch_resolved(&self.stream, &entry, &args, work)?;
                }
            } else {
                for _ in 0..5 {
                    unsafe {
                        self.modules.launch_resolved(&self.stream, &entry, &args, work)?;
                    }
                }
                self.stream.synchronize_raw()?;
                let mut start = self.stream.context().timing_event()?;
                let mut end = self.stream.context().timing_event()?;
                let mut samples = Vec::with_capacity(21);
                for _ in 0..21 {
                    start.record(&self.stream)?;
                    for _ in 0..50 {
                        unsafe {
                            self.modules.launch_resolved(&self.stream, &entry, &args, work)?;
                        }
                    }
                    end.record(&self.stream)?;
                    samples.push(start.elapsed_ms(&end)? * 1000. / 50.);
                }
                samples.sort_by(f32::total_cmp);
                println!(
                    "AXIS_TIMING {name} {} p25_us={:.6} median_us={:.6} p75_us={:.6}",
                    entry.name(),
                    samples[5],
                    samples[10],
                    samples[15]
                );
            }
            drop(guards);
            drop(axes_guard);
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            for (slot, buffer) in storage.iter().enumerate() {
                let wanted = if slot + 1 == storage.len() {
                    expected
                } else {
                    &initial[slot]
                };
                let mut actual = vec![0; wanted.len()];
                self.stream.memcpy_dtoh(buffer, &mut actual)?;
                if let Some(at) = actual.iter().zip(wanted).position(|(a, b)| a != b) {
                    anyhow::bail!("{name}: buffer {slot}, byte {at}: {} != {}", actual[at], wanted[at]);
                }
            }
            let mut actual_axes = vec![0; metadata.len()];
            self.stream.memcpy_dtoh(&axes, &mut actual_axes)?;
            ensure!(actual_axes == metadata, "{name}: metadata was modified");
        }
        self.stream.synchronize_raw()?;
        self.stream.context().check_err()?;
        Ok(())
    }
}

fn bytes<T: Copy>(values: &[T]) -> Vec<u8> {
    // Fixtures use primitive scalars, which have no uninitialized padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)).to_vec() }
}
struct Fixture {
    name: &'static str,
    dims: Vec<usize>,
    strides: [Vec<usize>; 3],
    timed: bool,
}
impl Fixture {
    fn len(&self) -> usize {
        self.dims.iter().product()
    }
    fn origins(&self) -> [usize; 3] {
        if self.timed { [4, 8, 12] } else { [1, 3, 5] }
    }
    fn output_origin(&self) -> usize {
        if self.timed { 4 } else { 2 }
    }
    fn span(&self, input: usize) -> usize {
        if self.len() == 0 {
            0
        } else {
            1 + self
                .dims
                .iter()
                .zip(&self.strides[input])
                .map(|(d, s)| (d - 1) * s)
                .sum::<usize>()
        }
    }
    fn layout(&self, input: usize) -> DynLayout {
        DynLayout::strided(&self.dims, &self.strides[input]).unwrap()
    }
    fn values(&self, input: usize) -> Vec<f32> {
        let origin = self.origins()[input];
        let mut values = vec![f32::from_bits(0x7fc1_2345); origin + self.span(input) + 4];
        for (i, value) in values[origin..origin + self.span(input)].iter_mut().enumerate() {
            *value = if self.name == "rounding" {
                // (1 + 2^-23) * (1 - 2^-23) - 1 is -2^-46 when fused, zero when split.
                f32::from_bits([0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000][input])
            } else {
                ((i * (input * 2 + 3) + input * 13) % 97 + 1) as f32
            };
        }
        values
    }
    fn output(&self) -> Vec<u8> {
        vec![0xa5; 4 * (self.output_origin() + self.len() + 4)]
    }
    fn pointer<T>(&self, address: usize, origin: usize) -> *const T {
        if self.len() == 0 {
            core::ptr::null()
        } else {
            (address as *const T).wrapping_add(origin)
        }
    }
    fn metadata(&self) -> Vec<u64> {
        self.dims
            .iter()
            .chain(self.strides.iter().flatten())
            .map(|&n| n as u64)
            .collect()
    }
    fn dense(&self) -> bool {
        (0..3).all(|input| self.layout(input).is_contiguous())
    }
    fn expected(&self, mut value: impl FnMut([usize; 3]) -> f32) -> Vec<u8> {
        let mut result = self.output();
        let mut coordinates = vec![0; self.dims.len()];
        // Independent forward odometer; no reverse div/mod decoder is reused.
        for at in 0..self.len() {
            let offsets = std::array::from_fn(|input| {
                self.origins()[input]
                    + coordinates
                        .iter()
                        .zip(&self.strides[input])
                        .map(|(i, s)| i * s)
                        .sum::<usize>()
            });
            let start = 4 * (self.output_origin() + at);
            result[start..start + 4].copy_from_slice(&value(offsets).to_ne_bytes());
            for axis in (0..coordinates.len()).rev() {
                coordinates[axis] += 1;
                if coordinates[axis] != self.dims[axis] {
                    break;
                }
                coordinates[axis] = 0;
            }
        }
        result
    }
}
fn fixtures() -> Vec<Fixture> {
    let mut empty = vec![1; 129];
    empty[0] = 0;
    vec![
        Fixture {
            name: "dense",
            dims: vec![1 << 20],
            strides: [vec![1], vec![1], vec![1]],
            timed: true,
        },
        Fixture {
            name: "pitched",
            dims: vec![1024, 1024],
            strides: [vec![1056, 1], vec![0, 1], vec![1088, 1]],
            timed: true,
        },
        Fixture {
            name: "external7",
            dims: vec![2, 2, 2, 2, 2, 2, 16384],
            strides: [
                vec![16384, 32768, 65536, 131072, 262144, 524288, 1],
                vec![0, 0, 0, 0, 0, 0, 1],
                vec![32768, 65536, 131072, 262144, 524288, 16384, 1],
            ],
            timed: true,
        },
        Fixture {
            name: "tail",
            dims: vec![3, 19],
            strides: [vec![1, 7], vec![0, 2], vec![2, 8]],
            timed: false,
        },
        Fixture {
            name: "inline6",
            dims: vec![2; 6],
            strides: [
                vec![1, 3, 9, 27, 81, 243],
                vec![0, 0, 0, 0, 0, 1],
                vec![2, 6, 18, 54, 162, 486],
            ],
            timed: false,
        },
        Fixture {
            name: "rounding",
            dims: vec![3, 19],
            strides: [vec![1, 7], vec![0, 2], vec![2, 8]],
            timed: false,
        },
        Fixture {
            name: "singleton",
            dims: vec![1],
            strides: [vec![99], vec![97], vec![103]],
            timed: false,
        },
        Fixture {
            name: "empty",
            dims: vec![0],
            strides: [vec![usize::MAX], vec![usize::MAX], vec![usize::MAX]],
            timed: false,
        },
        Fixture {
            name: "empty129",
            dims: empty,
            strides: std::array::from_fn(|_| vec![usize::MAX; 129]),
            timed: false,
        },
    ]
}

fn exercise<B: TestBackend>(directory: &Path, scope: Scope) -> Result<()> {
    let mut runner = Runner::<B>::new(directory, scope)?;
    let backend = runner.modules.gpu().backend;
    for fixture in fixtures() {
        let origins = fixture.origins();
        let out_origin = fixture.output_origin();
        let [a, b, c] = std::array::from_fn(|input| fixture.values(input));
        let output = fixture.output();
        let layouts = std::array::from_fn::<_, 3, _>(|input| fixture.layout(input));
        let unary = clumsy_kernels_unary::prepare(&layouts[0])?;
        let work = unary.work::<f32>()?;
        let expected = fixture.expected(|[i, _, _]| a[i] + 1.);
        runner.case(
            &format!("unary/{}", fixture.name),
            &clumsy_kernels::UNARY,
            &work,
            fixture.len(),
            fixture.timed,
            &[bytes(&a), output.clone()],
            unary.metadata(),
            &expected,
            |pointers, axes| {
                let args = unary
                    .bind(
                        fixture.pointer::<f32>(pointers[0], origins[0]),
                        fixture.pointer::<f32>(pointers[1], out_origin).cast_mut(),
                        1f32,
                    )
                    .with_metadata(axes as *const u8);
                let kernel = if scope == Scope::Mappers {
                    <UAdd<f32> as clumsy_kernels::unary::UnaryKernel<f32>>::STRIDED
                } else {
                    args.kernel_for(backend, &UAdd(1f32), &work)?
                };
                Ok((kernel, args))
            },
        )?;

        let binary = clumsy_kernels_binary::prepare(&layouts[0], &layouts[1])?;
        let work = binary.work::<f32>()?;
        let expected = fixture.expected(|[i, j, _]| a[i] + b[j]);
        let roles: &[bool] = if scope == Scope::Binary && fixture.name == "pitched" {
            &[false, true]
        } else {
            &[false]
        };
        for &general in roles {
            runner.case(
                &format!("binary/{}{}", fixture.name, if general { "-general" } else { "" }),
                &clumsy_kernels::BINARY,
                &work,
                fixture.len(),
                fixture.timed,
                &[bytes(&a), bytes(&b), output.clone()],
                binary.metadata(),
                &expected,
                |pointers, axes| {
                    let args = binary
                        .bind(
                            fixture.pointer::<f32>(pointers[0], origins[0]),
                            fixture.pointer::<f32>(pointers[1], origins[1]),
                            fixture.pointer::<f32>(pointers[2], out_origin).cast_mut(),
                        )
                        .with_metadata(axes as *const u8)
                        .with_parameter(Add);
                    let kernel = if general {
                        use clumsy_kernels_binary::{
                            BinaryEntry,
                            BinaryKernel,
                        };
                        <Add as BinaryKernel<f32>>::KERNELS[BinaryEntry::Strided as usize]
                    } else {
                        args.kernel_with_work(&work)?
                    };
                    Ok((kernel, args))
                },
            )?;
        }

        let copy = clumsy_kernels_data::PreparedCopy::<f32>::new(&layouts[0])?;
        let expected = fixture.expected(|[i, _, _]| a[i]);
        macro_rules! copy_case {
            ($variant:ident) => {
                runner.case(
                    &format!("copy/{}", fixture.name),
                    &clumsy_kernels::DATA,
                    &(),
                    fixture.len(),
                    fixture.timed,
                    &[bytes(&a), output.clone()],
                    copy.metadata(),
                    &expected,
                    |pointers, axes| {
                        let args = copy
                            .bind(
                                fixture.pointer::<f32>(pointers[0], origins[0]),
                                fixture.pointer::<f32>(pointers[1], out_origin).cast_mut(),
                            )
                            .with_metadata(axes as *const u8);
                        let BoundCopyArgs::$variant(args) = args else {
                            anyhow::bail!("copy representation changed while binding");
                        };
                        Ok((args.kernel(), args))
                    },
                )?
            };
        }
        match copy.bind(core::ptr::null(), core::ptr::null_mut()) {
            BoundCopyArgs::Flat(_) => copy_case!(Flat),
            BoundCopyArgs::Inline32(_) => copy_case!(Inline32),
            BoundCopyArgs::Strided64(_) => copy_case!(Strided64),
        }

        let words = fixture.metadata();
        let inline =
            clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&words, fixture.dims.len(), fixture.len());
        let dense = fixture.dense();
        let metadata = if dense || inline.is_some() {
            vec![]
        } else {
            bytes(&words)
        };
        let expected = fixture.expected(|[i, j, k]| a[i].mul_add(b[j], c[k]));
        if fixture.name == "rounding" {
            ensure!(
                a[origins[0]].mul_add(b[origins[1]], c[origins[2]]).to_bits() == 0xa880_0000,
                "rounding fixture must distinguish fused from split arithmetic"
            );
        }
        runner.case(
            &format!("fma/{}", fixture.name),
            &clumsy_kernels::TERNARY,
            &(),
            fixture.len(),
            fixture.timed,
            &[bytes(&a), bytes(&b), bytes(&c), output.clone()],
            &metadata,
            &expected,
            |pointers, axes| {
                let mut args = FmaArgs::new(
                    fixture.pointer::<f32>(pointers[0], origins[0]),
                    fixture.pointer::<f32>(pointers[1], origins[1]),
                    fixture.pointer::<f32>(pointers[2], origins[2]),
                    fixture.pointer::<f32>(pointers[3], out_origin).cast_mut(),
                    fixture.len(),
                    Fma::default(),
                );
                if !dense {
                    args = if let Some(inline) = inline {
                        args.with_inline(inline)
                    } else {
                        args.with_strides(axes as *const u64, fixture.dims.len())
                    };
                }
                Ok((<f32 as FmaKernel>::KERNEL, args))
            },
        )?;

        let masks: Vec<i64> = (0..a.len()).map(|i| if i % 3 == 0 { 0 } else { -7 }).collect();
        let mut on_true = b.clone();
        let mut on_false = c.clone();
        if !fixture.timed {
            for (i, x) in on_true.iter_mut().enumerate() {
                if i % 5 == 0 {
                    *x = f32::from_bits(0x7fc1_2345);
                }
            }
            for (i, x) in on_false.iter_mut().enumerate() {
                if i % 7 == 0 {
                    *x = -0.;
                }
            }
        }
        let expected = fixture.expected(|[i, j, k]| if masks[i] != 0 { on_true[j] } else { on_false[k] });
        runner.case(
            &format!("where/{}", fixture.name),
            &clumsy_kernels::TERNARY,
            &(),
            fixture.len(),
            fixture.timed,
            &[bytes(&masks), bytes(&on_true), bytes(&on_false), output],
            &metadata,
            &expected,
            |pointers, axes| {
                let mut args = WhereArgs::new(
                    fixture.pointer::<i64>(pointers[0], origins[0]),
                    fixture.pointer::<f32>(pointers[1], origins[1]),
                    fixture.pointer::<f32>(pointers[2], origins[2]),
                    fixture.pointer::<f32>(pointers[3], out_origin).cast_mut(),
                    fixture.len(),
                );
                if !dense {
                    args = if let Some(inline) = inline {
                        args.with_inline(inline)
                    } else {
                        args.with_strides(axes as *const u64, fixture.dims.len())
                    };
                }
                Ok((<i64 as WhereKernel<f32>>::KERNEL, args))
            },
        )?;
    }
    if scope == Scope::All {
        extra_cases(&mut runner)?;
    }
    Ok(())
}
fn extra_cases<B: TestBackend>(runner: &mut Runner<B>) -> Result<()> {
    use clumsy_compute::{
        element::packet::Axes,
        memory::Global,
        ops::Exp,
    };
    use clumsy_kernels_data::{
        cast::{
            CastArgs,
            CastKernel,
        },
        checked_cast::{
            CheckedCastArgs,
            CheckedCastKernel,
        },
    };
    use clumsy_kernels_indexing::{
        IndexOp,
        PreparedIndex,
        arguments::{
            ValidateArgs,
            ValidateKernel,
        },
        backward::{
            IndexBackwardArgs,
            IndexBackwardKernel,
        },
    };
    use clumsy_kernels_ternary::clamp::{
        ClampArgs,
        ClampKernel,
    };
    use clumsy_kernels_unary::backward::{
        BackwardKernel,
        Prepared,
        WriteMode,
    };

    let fixture = Fixture {
        name: "external",
        dims: vec![2, 3],
        strides: [vec![7, 2], vec![1, 5], vec![0, 2]],
        timed: false,
    };
    let [a, b, c] = std::array::from_fn(|i| fixture.values(i));
    let origins = fixture.origins();
    let out = fixture.output_origin();
    let backward = Prepared::new(&fixture.layout(0), &fixture.layout(1), &fixture.layout(2))?;
    for mode in [WriteMode::Overwrite, WriteMode::Add] {
        let mut initial = fixture.output();
        let add = if mode == WriteMode::Add { 7f32 } else { 0. };
        if mode == WriteMode::Add {
            initial[4 * out..4 * (out + fixture.len())].copy_from_slice(&bytes(&vec![add; fixture.len()]));
        }
        let expected = fixture.expected(|[_, j, k]| add + b[j] * c[k]);
        runner.case(
            &format!("backward/{mode:?}"),
            &clumsy_kernels::UNARY,
            &(),
            fixture.len(),
            false,
            &[bytes(&a), bytes(&b), bytes(&c), initial],
            &bytes(backward.metadata()),
            &expected,
            |p, axes| {
                Ok((
                    <Exp as BackwardKernel<f32>>::BACKWARD,
                    backward
                        .bind(
                            fixture.pointer(p[0], origins[0]),
                            fixture.pointer(p[1], origins[1]),
                            fixture.pointer(p[2], origins[2]),
                            fixture.pointer::<f32>(p[3], out).cast_mut(),
                            (),
                            mode,
                        )
                        .with_metadata(axes as *const u64),
                ))
            },
        )?;
    }
    let expected = fixture.expected(|[i, j, k]| {
        let low = if a[i] < b[j] { b[j] } else { a[i] };
        if low > c[k] { c[k] } else { low }
    });
    runner.case(
        "clamp/external",
        &clumsy_kernels::TERNARY,
        &(),
        fixture.len(),
        false,
        &[bytes(&a), bytes(&b), bytes(&c), fixture.output()],
        &bytes(&fixture.metadata()),
        &expected,
        |p, axes| {
            Ok((
                <f32 as ClampKernel>::KERNEL,
                ClampArgs {
                    input: Global::new(fixture.pointer(p[0], origins[0])),
                    min: Global::new(fixture.pointer(p[1], origins[1])),
                    max: Global::new(fixture.pointer(p[2], origins[2])),
                    output: Global::new_mut(fixture.pointer::<f32>(p[3], out).cast_mut()),
                    axes: Axes::external(Global::new(axes as *const u64), 2),
                    len: fixture.len() as u64,
                },
            ))
        },
    )?;

    for empty in [false, true] {
        let indices = [1i64, 88, i64::MAX, 88, -1];
        let expected = bytes(&[77u64, if empty { 0 } else { 3 }, 77]);
        runner.case(
            if empty { "validate/empty" } else { "validate/strided" },
            &clumsy_kernels::INDEXING,
            &(),
            1,
            false,
            &[bytes(&indices), bytes(&[77u64; 3])],
            &bytes(&[3u64, 2]),
            &expected,
            |p, axes| {
                Ok((
                    <i64 as ValidateKernel>::VALIDATE,
                    ValidateArgs::new(
                        if empty { core::ptr::null() } else { p[0] as *const i64 },
                        (p[1] + 8) as *mut u64,
                        if empty { core::ptr::null() } else { axes as *const u64 },
                        if empty { 0 } else { 1 },
                        if empty { 0 } else { 3 },
                        3,
                    ),
                ))
            },
        )?;
    }
    let source = [91f32, 10., 20., 30., 91., 91., 40., 50., 60., 91.];
    let indices = [88i64, 2, 88, i64::MAX, 88, 0, 88, 2, 88];
    let read = PreparedIndex::new(
        IndexOp::IndexSelect,
        &DynLayout::strided(&[2, 3], &[5, 1])?,
        &DynLayout::strided(&[4], &[2])?,
        None,
        1,
    )?;
    let mut expected = vec![91f32; 10];
    expected[1..9].copy_from_slice(&[30., 0., 10., 30., 60., 0., 40., 60.]);
    runner.case(
        "index/read",
        &clumsy_kernels::INDEXING,
        &(),
        8,
        false,
        &[bytes(&source), bytes(&indices), bytes(&[91f32; 10])],
        &bytes(read.metadata()),
        &bytes(&expected),
        |p, axes| {
            Ok((
                read.kernel::<i64, f32>(),
                read.bind(
                    (p[0] + 4) as *const f32,
                    (p[1] + 8) as *const i64,
                    core::ptr::null(),
                    (p[2] + 4) as *mut f32,
                )
                .with_metadata(axes as *const u64),
            ))
        },
    )?;
    let source = [
        91f32, 1., 91., 2., 91., 3., 91., 4., 91., 91., 5., 91., 6., 91., 7., 91., 8., 91.,
    ];
    let indices = [88i64, 2, 0, 2, i64::MAX, 88];
    let base = [91f32, 10., 20., 30., 91., 91., 40., 50., 60., 91.];
    let update = PreparedIndex::new(
        IndexOp::ScatterAdd,
        &DynLayout::strided(&[2, 4], &[9, 2])?,
        &DynLayout::strided(&[2, 4], &[0, 1])?,
        Some(&DynLayout::strided(&[2, 3], &[5, 1])?),
        1,
    )?;
    let expected = [91f32, 12., 20., 34., 46., 50., 72., 91.];
    runner.case(
        "index/update",
        &clumsy_kernels::INDEXING,
        &(),
        6,
        false,
        &[bytes(&source), bytes(&indices), bytes(&base), bytes(&[91f32; 8])],
        &bytes(update.metadata()),
        &bytes(&expected),
        |p, axes| {
            Ok((
                update.kernel::<i64, f32>(),
                update
                    .bind(
                        (p[0] + 4) as *const f32,
                        (p[1] + 8) as *const i64,
                        (p[2] + 4) as *const f32,
                        (p[3] + 4) as *mut f32,
                    )
                    .with_metadata(axes as *const u64),
            ))
        },
    )?;
    let indices = [88i64, 2, 0, 2, i64::MAX, 88];
    for (mode, n, gradient, want) in [
        (0u32, 3usize, vec![1f32, 2., 3., 4.], vec![2f32, 0., 4.]),
        (1, 4, vec![10., 20., 30.], vec![30., 10., 30., 0.]),
        (2, 4, vec![10., 20., 30.], vec![0., 10., 30., 0.]),
        (3, 3, vec![10., 20., 30.], vec![0., 20., 0.]),
    ] {
        let words = [1u64, n as u64, 1, gradient.len() as u64, gradient.len() as u64, 1, 0, 1];
        let gradient = [vec![91f32], gradient, vec![91f32]].concat();
        let expected = [vec![91f32], want, vec![91f32]].concat();
        runner.case(
            &format!("index/backward{mode}"),
            &clumsy_kernels::INDEXING,
            &(),
            n,
            false,
            &[bytes(&indices), bytes(&gradient), bytes(&vec![91f32; n + 2])],
            &bytes(&words),
            &bytes(&expected),
            |p, axes| {
                Ok((
                    <i64 as IndexBackwardKernel<f32>>::BACKWARD,
                    IndexBackwardArgs {
                        indices: Global::new((p[0] + 8) as *const i64),
                        gradient: Global::new((p[1] + 4) as *const f32),
                        output: Global::new_mut((p[2] + 4) as *mut f32),
                        axes: Axes::external(Global::new(axes as *const u64), 2),
                        len: n as u64,
                        axis: 1,
                        index_count: 4,
                        mode,
                        vector_indices: 1,
                    },
                ))
            },
        )?;
    }
    let source = [91f32, 1.25, 91., -2.5, 91., 4.75, 91.];
    runner.case(
        "cast/strided",
        &clumsy_kernels::DATA,
        &(),
        3,
        false,
        &[bytes(&source), bytes(&[91f64; 5])],
        &bytes(&[3u64, 2]),
        &bytes(&[91f64, 1.25, -2.5, 4.75, 91.]),
        |p, axes| {
            Ok((
                <f32 as CastKernel<f64>>::KERNEL,
                CastArgs::new((p[0] + 4) as *const f32, (p[1] + 8) as *mut f64, 3).with_strides(axes as *const u64, 1),
            ))
        },
    )?;
    type Expansion = clumsy_compute::FloatExpansion32<2>;
    let source = [91f64, 1.25, 91., f64::INFINITY, 91., f64::MAX, 91.];
    let initial = vec![0xa5; 64];
    let mut expected = initial.clone();
    expected[8..32].copy_from_slice(&bytes(&[
        Expansion { limbs: [1.25, 0.] },
        Expansion { limbs: [0., 0.] },
        Expansion { limbs: [0., 0.] },
    ]));
    expected[40..43].copy_from_slice(&[0, 1, 2]);
    runner.case(
        "checked_cast/strided",
        &clumsy_kernels::DATA,
        &(),
        3,
        false,
        &[bytes(&source), initial],
        &bytes(&[3u64, 2]),
        &expected,
        |p, axes| {
            Ok((
                <f64 as CheckedCastKernel<Expansion>>::KERNEL,
                CheckedCastArgs::new(
                    (p[0] + 8) as *const f64,
                    (p[1] + 8) as *mut Expansion,
                    (p[1] + 40) as *mut u8,
                    3,
                    axes as *const u64,
                    1,
                ),
            ))
        },
    )?;
    Ok(())
}
fn image_directory() -> Result<std::path::PathBuf> {
    Ok(std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .context("set CLUMSY_KERNEL_IMAGES to the matching supplied image directory")?
        .into())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA images and device zero"]
fn cuda_axis_packets() -> Result<()> {
    exercise::<clumsy_gpu_driver::Cuda>(&image_directory()?, Scope::All)
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires supplied HIP images and device zero"]
fn hip_axis_packets() -> Result<()> {
    exercise::<clumsy_gpu_driver::Hip>(&image_directory()?, Scope::All)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA unary/ternary images and device zero"]
fn cuda_mapper_work() -> Result<()> {
    exercise::<clumsy_gpu_driver::Cuda>(&image_directory()?, Scope::Mappers)
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires supplied HIP unary/ternary images and device zero"]
fn hip_mapper_work() -> Result<()> {
    exercise::<clumsy_gpu_driver::Hip>(&image_directory()?, Scope::Mappers)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA binary image and device zero"]
fn cuda_binary_policy() -> Result<()> {
    exercise::<clumsy_gpu_driver::Cuda>(&image_directory()?, Scope::Binary)
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires supplied HIP binary image and device zero"]
fn hip_binary_policy() -> Result<()> {
    exercise::<clumsy_gpu_driver::Hip>(&image_directory()?, Scope::Binary)
}
