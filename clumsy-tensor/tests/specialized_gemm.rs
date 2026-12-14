//! The same fixtures exercise each specialized algorithm on CPU and exact native images.
use clumsy_compute::{
    DynLayout,
    TypedKernel,
    memory::Global,
};
use clumsy_kernels::nn::{
    PreparedMatmul,
    arguments::WideMatmulArgs,
    matmul::{
        direct,
        fallback,
        fragment,
        fused,
        overlap,
        splitk,
    },
};
use clumsy_tensor::Result;

#[derive(Clone, Copy)]
enum Worker {
    Dense(TypedKernel<WideMatmulArgs<f32>>),
    Split { parts: usize, fused: bool },
}
impl Worker {
    fn name(self) -> &'static str {
        match self {
            Self::Dense(kernel) => kernel.name(),
            Self::Split { fused: true, .. } => fused::clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED.name(),
            Self::Split { fused: false, .. } => splitk::clumsy_gemm_alu_splitk_64x128_f32::TYPED.name(),
        }
    }
    fn parts(self) -> usize {
        match self {
            Self::Dense(_) => 1,
            Self::Split { parts, .. } => parts,
        }
    }
    fn repeats(self) -> usize {
        if matches!(self, Self::Split { fused: true, .. }) {
            3
        } else {
            1
        }
    }
}
fn cases() -> Vec<(Worker, [usize; 3])> {
    let mut cases = Vec::new();
    for kernel in [fallback::clumsy_gemm_alu_shared64_fma_f32::TYPED] {
        for shape in [[65, 97, 33], [128, 256, 128]] {
            cases.push((Worker::Dense(kernel), shape));
        }
    }
    for kernel in [
        fragment::clumsy_gemm_simt_frag4_64_f32::TYPED,
        direct::clumsy_gemm_alu_direct_a_s1_f32::TYPED,
        overlap::clumsy_gemm_alu_direct_a_overlap2_f32::TYPED,
    ] {
        for shape in [[64, 128, 16], [128, 256, 128]] {
            cases.push((Worker::Dense(kernel), shape));
        }
    }
    for parts in [2, 4, 8] {
        for fused in [false, true] {
            cases.push((Worker::Split { parts, fused }, [128, 256, parts * 32]));
        }
    }
    cases
}
struct Fixture {
    shape: [usize; 3],
    a: Vec<f32>,
    b: Vec<f32>,
    expected: Vec<(f64, f64)>,
}
impl Fixture {
    fn new(shape: [usize; 3]) -> Self {
        let [m, n, k] = shape;
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 31 + 17) % 251) as f32 / 1009. - 0.12)
            .collect();
        let b: Vec<_> = (0..k * n).map(|i| ((i * 37 + 9) % 271) as f32 / 1031. - 0.13).collect();
        let expected = (0..m * n)
            .map(|i| {
                let mut sum = 0f64;
                let mut abs = 0f64;
                for p in 0..k {
                    let product = f64::from(a[i / n * k + p]) * f64::from(b[p * n + i % n]);
                    sum += product;
                    abs += product.abs();
                }
                (sum, 2.5e-6 + 2.5e-6 * (sum.abs() + abs))
            })
            .collect();
        Self { shape, a, b, expected }
    }
    fn check(&self, worker: Worker, output: &[f32], partial: &[f32], counters: &[u32]) {
        let [m, n, _] = self.shape;
        assert!(
            partial[..4]
                .iter()
                .chain(&partial[4 + worker.parts() * m * n..])
                .all(|&x| x == 99.)
        );
        self.check_output(worker.name(), output);
        if let Worker::Split { parts, fused: true } = worker {
            assert!(counters.iter().all(|&x| x == parts as u32));
        }
    }
    fn check_output(&self, name: &str, output: &[f32]) {
        let [m, n, _] = self.shape;
        assert!(output[..4].iter().chain(&output[4 + m * n..]).all(|&x| x == 99.));
        for (i, &(expected, tolerance)) in self.expected.iter().enumerate() {
            let error = (f64::from(output[4 + i]) - expected).abs();
            assert!(
                error <= tolerance,
                "{name} {:?} cell={i} error={error} tolerance={tolerance}",
                self.shape
            );
        }
    }
}
trait Launch {
    unsafe fn launch<A>(&self, kernel: &TypedKernel<A>, args: A) -> Result<()>;
}
struct Host;
impl Launch for Host {
    unsafe fn launch<A>(&self, kernel: &TypedKernel<A>, args: A) -> Result<()> {
        unsafe {
            kernel.dispatch(args);
        }
        Ok(())
    }
}
unsafe fn run(
    device: &impl Launch,
    worker: Worker,
    fixture: &Fixture,
    a: *const f32,
    b: *const f32,
    output: *mut f32,
    partial: *mut f32,
    counters: *mut u32,
) -> Result<()> {
    for p in [a, b, output.cast_const(), partial.cast_const()] {
        assert_eq!(p as usize & 15, 0);
    }
    let [m, n, k] = fixture.shape;
    match worker {
        Worker::Dense(kernel) => {
            let prepared = PreparedMatmul::new(&DynLayout::contiguous(&[m, k])?, &DynLayout::contiguous(&[k, n])?)?;
            unsafe {
                device.launch(&kernel, prepared.bind(a, b, output))?;
            }
        }
        Worker::Split { parts, fused: true } => unsafe {
            device.launch(
                &fused::clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED,
                fused::SplitKFusedArgs {
                    lhs: Global::new(a),
                    rhs: Global::new(b),
                    partial: Global::new_mut(partial),
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    partitions: parts as u64,
                    output: Global::new_mut(output),
                    completed: Global::new_mut(counters),
                },
            )?;
        },
        Worker::Split { parts, fused: false } => unsafe {
            device.launch(
                &splitk::clumsy_gemm_alu_splitk_64x128_f32::TYPED,
                splitk::SplitKArgs {
                    lhs: Global::new(a),
                    rhs: Global::new(b),
                    partial: Global::new_mut(partial),
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    partitions: parts as u64,
                },
            )?;
            device.launch(
                &splitk::clumsy_gemm_alu_splitk_reduce_f32::TYPED,
                splitk::SplitKReduceArgs {
                    partial: Global::new(partial),
                    output: Global::new_mut(output),
                    m: m as u64,
                    n: n as u64,
                    partitions: parts as u64,
                },
            )?;
        },
    }
    Ok(())
}
#[test]
fn cpu_tiled_transposed_rhs() -> Result<()> {
    for (kernel, [m, n, k]) in [
        (fallback::clumsy_gemm_alu_shared64_fma_f32::TYPED, [65, 97, 33]),
        (direct::clumsy_gemm_alu_direct_a_bt_f32::TYPED, [128, 256, 48]),
    ] {
        let fixture = Fixture::new([m, n, k]);
        let bt: Vec<_> = (0..n * k).map(|i| fixture.b[(i % k) * n + i / k]).collect();
        let prepared = PreparedMatmul::new(&DynLayout::contiguous(&[m, k])?, &DynLayout::strided(&[k, n], &[1, k])?)?;
        let mut output = vec![99.; m * n + 8];
        unsafe {
            kernel.dispatch(prepared.bind(fixture.a.as_ptr(), bt.as_ptr(), output.as_mut_ptr().add(4)));
        }
        fixture.check_output(kernel.name(), &output);
    }
    Ok(())
}
#[test]
fn cpu_all_specialized_workers() -> Result<()> {
    for (worker, shape) in cases() {
        let fixture = Fixture::new(shape);
        let [m, n, _] = shape;
        let mut output = vec![99.; m * n + 8];
        let mut partial = vec![99.; worker.parts() * m * n + 8];
        let mut counters = vec![u32::MAX; m.div_ceil(64) * n.div_ceil(128)];
        for _ in 0..worker.repeats() {
            output.fill(99.);
            counters.fill(0);
            unsafe {
                run(
                    &Host,
                    worker,
                    &fixture,
                    fixture.a.as_ptr(),
                    fixture.b.as_ptr(),
                    output.as_mut_ptr().add(4),
                    partial.as_mut_ptr().add(4),
                    counters.as_mut_ptr(),
                )?;
            }
            fixture.check(worker, &output, &partial, &counters);
        }
        println!(
            "SPECIALIZED_PASS CPU {} {shape:?} parts={}",
            worker.name(),
            worker.parts()
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn native<B: clumsy_gpu_driver::GpuBackend>(
    device: &impl Launch,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
) -> Result<()> {
    for (worker, shape) in cases() {
        let fixture = Fixture::new(shape);
        let [m, n, _] = shape;
        let a = stream.clone_htod(&fixture.a)?;
        let b = stream.clone_htod(&fixture.b)?;
        let guards = vec![99f32; m * n + 8];
        let mut output = stream.clone_htod(&guards)?;
        let mut partial = stream.clone_htod(&vec![99f32; worker.parts() * m * n + 8])?;
        let zero = vec![0u32; m.div_ceil(64) * n.div_ceil(128)];
        let mut counters = stream.clone_htod(&vec![u32::MAX; zero.len()])?;
        for _ in 0..worker.repeats() {
            stream.memcpy_htod(&mut output, &guards)?;
            stream.memcpy_htod(&mut counters, &zero)?;
            {
                let (ap, _a) = a.device_ptr(stream)?;
                let (bp, _b) = b.device_ptr(stream)?;
                let (cp, _c) = output.device_ptr_mut(stream)?;
                let (pp, _p) = partial.device_ptr_mut(stream)?;
                let (fp, _f) = counters.device_ptr_mut(stream)?;
                unsafe {
                    run(
                        device,
                        worker,
                        &fixture,
                        ap as *const f32,
                        bp as *const f32,
                        (cp as *mut f32).add(4),
                        (pp as *mut f32).add(4),
                        fp as *mut u32,
                    )?;
                }
            }
            fixture.check(
                worker,
                &stream.clone_dtoh(&output)?,
                &stream.clone_dtoh(&partial)?,
                &stream.clone_dtoh(&counters)?,
            );
        }
        println!(
            "SPECIALIZED_PASS native {} {shape:?} parts={}",
            worker.name(),
            worker.parts()
        );
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn prepared_candidates<B: clumsy_gpu_driver::GpuBackend>(
    runtime: &mut clumsy_kernels::ModuleRuntime<'_>,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
) -> Result<()> {
    use clumsy_kernels::{
        autotune::AutotunableImpl,
        gemm::GemmImpl,
    };
    let fixture = Fixture::new([128, 256, 512]);
    let [m, n, k] = fixture.shape;
    let a = stream.clone_htod(&fixture.a)?;
    let b = stream.clone_htod(&fixture.b)?;
    let guards = vec![99f32; m * n + 8];
    let mut output = stream.clone_htod(&guards)?;
    let prepared = PreparedMatmul::new(&DynLayout::contiguous(&[m, k])?, &DynLayout::contiguous(&[k, n])?)?;
    let choices = GemmImpl::candidates(
        runtime,
        &prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
        clumsy_kernels::TuningLevel::Parameters,
    )?;
    assert_eq!(choices.len(), 11, "five nonsplit and six split-K candidates");
    for partitions in [2, 4, 8] {
        for fused in [false, true] {
            assert!(choices.contains(&GemmImpl::SplitK { partitions, fused }));
        }
    }
    for choice in choices {
        let (ap, _a) = a.device_ptr(stream)?;
        let (bp, _b) = b.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = prepared.bind(ap as *const f32, bp as *const f32, unsafe { (cp as *mut f32).add(4) });
        let mut invocation = choice.prepare(runtime, &args)?.expect("qualified native candidate");
        for _ in 0..3 {
            unsafe {
                choice.run(runtime, &mut invocation)?;
            }
        }
        drop(_c);
        fixture.check_output(&format!("{choice:?}"), &stream.clone_dtoh(&output)?);
        stream.memcpy_htod(&mut output, &guards)?;
        println!("SPECIALIZED_PREPARED_PASS {choice:?}");
    }
    Ok(())
}
macro_rules! native_test {
    ($feature:literal,$device:ty,$name:ident) => {
        #[cfg(feature=$feature)]
        impl Launch for $device {
            unsafe fn launch<A>(&self, kernel: &TypedKernel<A>, args: A) -> Result<()> {
                let decision = unsafe { self.launch(&clumsy_kernels::NN, kernel, &args, &())? };
                assert!(matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)));
                Ok(())
            }
        }
        #[cfg(feature=$feature)]
        #[test]
        #[ignore = "requires the exact NN images in CLUMSY_GEMM_IMAGES"]
        fn $name() -> Result<()> {
            let path =
                std::env::var_os("CLUMSY_GEMM_IMAGES").ok_or_else(|| anyhow::anyhow!("set CLUMSY_GEMM_IMAGES"))?;
            let device = <$device>::with_images(
                0,
                clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
            )?;
            native(&device, device.stream())?;
            device.with_module(&clumsy_kernels::NN, |rt| prepared_candidates(rt, device.stream()))?;
            device.context().check_err()?;
            Ok(())
        }
    };
}
native_test!("cuda", clumsy_tensor::CudaDevice, cuda_all_specialized_workers);
native_test!("hip", clumsy_tensor::HipDevice, hip_all_specialized_workers);
