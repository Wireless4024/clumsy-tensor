use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};

fn exact_prefix(values: &[f32]) -> Vec<f32> {
    let mut sum = 0f64;
    values
        .iter()
        .map(|&value| {
            sum += f64::from(value);
            sum as f32
        })
        .collect()
}

async fn check_values(value: Tensor, dims: &[usize], expected: &[f32]) -> Result<()> {
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims);
    let value = value.contiguous().await?.to_device(&Device::Cpu).await?;
    assert_eq!(&*value.as_slice::<f32>()?, expected);
    Ok(())
}

async fn check_wide_scan(device: Device) -> Result<()> {
    // One-launch side, first admitted tail, and a wider partition boundary.
    for cols in [10240usize, 10241, 16385] {
        let values = (0..cols)
            .map(|i| ((i * 13 + 7) % 31) as f32 / 32. - 15. / 32.)
            .collect::<Vec<_>>();
        let expected = exact_prefix(&values);
        let input = Tensor::from_slice_on(&values, &[1, cols], &device).await?;
        check_values(input.cumsum(-1).await?, &[1, cols], &expected).await?;
    }

    let cols = 16385usize;
    let values = (0..cols)
        .map(|i| ((i * 11 + 3) % 29) as f32 / 16. - 14. / 16.)
        .collect::<Vec<_>>();
    let expected = exact_prefix(&values);
    // Moving a dense singleton axis can preserve noncanonical strides while
    // remaining contiguous. The scan still promises a fresh dense output.
    let dense_column = Tensor::from_slice_on(&values, &[cols, 1], &device).await?;
    check_values(dense_column.cumsum(0).await?, &[cols, 1], &expected).await?;
    let interleaved = values.iter().flat_map(|&x| [x, 12345.]).collect::<Vec<_>>();
    let strided = Tensor::from_slice_on(&interleaved, &[cols, 2], &device)
        .await?
        .narrow(1, 0, 1)?
        .permute(&[1, 0])?;
    assert!(!strided.layout().is_contiguous());
    check_values(strided.cumsum(-1).await?, &[1, cols], &expected).await?;
    // Move a genuinely strided non-last axis into the same wide-row caller.
    let column = strided.permute(&[1, 0])?;
    check_values(column.cumsum(0).await?, &[cols, 1], &expected).await?;

    let tracked = Tensor::from_slice_on(&values, &[1, cols], &device).await?.with_grad()?;
    let seed_values = (0..cols)
        .map(|i| ((i * 7 + 5) % 19) as f32 / 16. - 9. / 16.)
        .collect::<Vec<_>>();
    let seed = Tensor::from_slice_on(&seed_values, &[1, cols], &device).await?;
    let gradients = backward(&tracked.cumsum(-1).await?, Some(&seed), BackwardMode::Detached).await?;
    let actual = gradients.get(&tracked)?.unwrap();
    let mut expected = vec![0.; cols];
    let mut suffix = 0f64;
    for i in (0..cols).rev() {
        suffix += f64::from(seed_values[i]);
        expected[i] = suffix as f32;
    }
    check_values(actual.clone(), &[1, cols], &expected).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_wide_scan() -> Result<()> {
    check_wide_scan(Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and reduce/data/indexing in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_wide_scan() -> Result<()> {
    let directory = std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?;
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    check_wide_scan(Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and reduce/data/indexing in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_wide_scan() -> Result<()> {
    let directory = std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?;
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    check_wide_scan(Device::hip_with_images(0, images)?).await
}

async fn backward_matches_composition(input: Tensor, seed: Tensor, dim: usize) -> Result<()> {
    let input = input.with_grad()?;
    let cols = input.layout().dim(dim);
    let reverse = (0..cols).rev().map(|i| i as i64).collect::<Vec<_>>();
    let reverse = Tensor::from_slice_on(&reverse, &[cols], &input.device().to_owned()).await?;
    let expected = seed
        .index_select(&reverse, dim)
        .await?
        .cumsum(dim)
        .await?
        .index_select(&reverse, dim)
        .await?;
    let output = input.cumsum(dim).await?;
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    let actual = gradients
        .get(&input)?
        .unwrap()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?;
    let expected = expected.contiguous().await?.to_device(&Device::Cpu).await?;
    assert_eq!(actual.layout(), expected.layout());
    for (index, (&a, &b)) in actual
        .as_slice::<f32>()?
        .iter()
        .zip(expected.as_slice::<f32>()?.iter())
        .enumerate()
    {
        if b.is_nan() {
            assert!(a.is_nan(), "NaN at {index}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "same-tree cotangent at {index}: {a} vs {b}");
        }
    }
    Ok(())
}

async fn check_reverse_backward(device: Device) -> Result<()> {
    use clumsy_tensor::{
        DynLayout,
        TensorError,
    };
    for (rows, cols) in [
        (0, 8),
        (2, 0),
        (1, 1),
        (513, 1),
        (4097, 8),
        (17, 1025),
        (1, 2049),
        (1, 10241),
        (1, 16385),
    ] {
        let input = Tensor::from_slice_on(&vec![0.25f32; rows * cols], &[rows, cols], &device).await?;
        let pitch = 2 * cols + 3;
        let mut values = vec![-99.; rows * pitch + 3];
        for r in 0..rows {
            for c in 0..cols {
                values[1 + r * pitch + 2 * c] = ((r * 7 + c * 13) % 41) as f32 * 0.0137 - 0.19;
            }
        }
        let seed = Tensor::from_slice_on(&values, &[values.len()], &device)
            .await?
            .view(DynLayout::strided(&[rows, cols], &[pitch, 2])?, 1)?;
        backward_matches_composition(input, seed, 1).await?;
    }

    let cols = 10241;
    let input = Tensor::from_slice_on(&vec![0.25f32; cols], &[1, cols], &device)
        .await?
        .with_grad()?;
    let output = input.cumsum(-1).await?;
    // Ordinary backward uses a one-scalar broadcast seed. It must be packed
    // before a dense reverse scan, including Fast's first partitioned width.
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    let expected = (1..=cols).rev().map(|i| i as f32).collect::<Vec<_>>();
    check_values(gradients.get(&input)?.unwrap().clone(), &[1, cols], &expected).await?;

    let seed = Tensor::from_slice_on(&vec![1f32; cols], &[1, cols], &device)
        .await?
        .with_grad()?;
    let error = backward(&output, Some(&seed), BackwardMode::Recorded)
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::HigherOrderNotSupported {
            operation: "clumsy.function.cumsum_rows"
        })
    ));

    let input = Tensor::from_slice_on(&vec![0f32; 33 * 3], &[33, 3], &device)
        .await?
        .with_grad()?;
    let values = (0..33 * 3).map(|i| (i % 17) as f32 / 16. - 0.5).collect::<Vec<_>>();
    let seed = Tensor::from_slice_on(&values, &[33, 3], &device).await?;
    let gradients = backward(&input.cumsum(0).await?, Some(&seed), BackwardMode::Detached).await?;
    let mut expected = vec![0.; values.len()];
    for col in 0..3 {
        let mut suffix = 0f64;
        for row in (0..33).rev() {
            suffix += f64::from(values[row * 3 + col]);
            expected[row * 3 + col] = suffix as f32;
        }
    }
    check_values(gradients.get(&input)?.unwrap().clone(), &[33, 3], &expected).await?;

    let cols = 16385;
    let values = (0..cols).map(|i| (i % 19) as f32 * 0.0137 - 0.1).collect::<Vec<_>>();
    let column = Tensor::from_slice_on(&values, &[cols, 1], &device).await?;
    let seed = column.permute(&[1, 0])?;
    assert!(seed.layout().is_contiguous());
    assert_ne!(seed.layout(), &DynLayout::contiguous(&[1, cols])?);
    backward_matches_composition(column.permute(&[1, 0])?, seed, 1).await?;
    assert!(
        Tensor::from_slice_on(&[1f64, 2.], &[2], &device)
            .await?
            .cumsum(-1)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn portable_backward_rows_cpu_reverse_scan() -> Result<()> {
    check_reverse_backward(Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and reduce/data/indexing in CLUMSY_TEST_KERNEL_IMAGES"]
async fn portable_backward_rows_cuda_reverse_scan() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    check_reverse_backward(device.clone()).await?;
    native_reverse_scan::check(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and reduce/data/indexing in CLUMSY_TEST_KERNEL_IMAGES"]
async fn portable_backward_rows_hip_reverse_scan() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    check_reverse_backward(device.clone()).await?;
    native_reverse_scan::check(device).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod native_reverse_scan {
    use super::*;
    use clumsy_compute::{
        TypedKernel,
        launch::{
            LaunchContext,
            LaunchDecision,
            PlanResult,
        },
        memory::Global,
    };
    use clumsy_kernels::{
        REDUCE,
        reduce::{
            arguments::RowArgs,
            scan::{
                ScanDirection,
                ScanPlan,
            },
        },
    };

    const GUARD: usize = 16;
    const POISON: u32 = 0x7f7f_ffed;

    enum Buffer {
        #[cfg(feature = "cuda")]
        Cuda(clumsy_tensor::CudaAllocation),
        #[cfg(feature = "hip")]
        Hip(clumsy_tensor::HipAllocation),
    }
    impl Buffer {
        fn copy(values: &[f32], device: &Device) -> Result<Self> {
            let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>();
            match device {
                #[cfg(feature = "cuda")]
                Device::Cuda(device) => Ok(Self::Cuda(clumsy_tensor::CudaAllocation::copy(&bytes, device)?)),
                #[cfg(feature = "hip")]
                Device::Hip(device) => Ok(Self::Hip(clumsy_tensor::HipAllocation::copy(&bytes, device)?)),
                _ => unreachable!("native fixture"),
            }
        }
        fn read<T>(&self, f: impl FnOnce(u64) -> T) -> T {
            match self {
                #[cfg(feature = "cuda")]
                Self::Cuda(value) => {
                    let (at, _guard) = value.read();
                    f(at)
                }
                #[cfg(feature = "hip")]
                Self::Hip(value) => {
                    let (at, _guard) = value.read();
                    f(at)
                }
            }
        }
        fn write<T>(&mut self, f: impl FnOnce(u64) -> T) -> T {
            match self {
                #[cfg(feature = "cuda")]
                Self::Cuda(value) => {
                    let (at, _guard) = value.write();
                    f(at)
                }
                #[cfg(feature = "hip")]
                Self::Hip(value) => {
                    let (at, _guard) = value.write();
                    f(at)
                }
            }
        }
        async fn download(&self) -> Result<Vec<f32>> {
            // SAFETY: every buffer was fully initialized by copy. The kernels
            // write only initialized F32 slots, ordered on the same owner stream.
            let host = unsafe {
                match self {
                    #[cfg(feature = "cuda")]
                    Self::Cuda(value) => value.download().await?,
                    #[cfg(feature = "hip")]
                    Self::Hip(value) => value.download().await?,
                }
            };
            // SAFETY: copy and all writes preserve complete initialized F32s.
            Ok(unsafe { host.slice::<f32>() }.to_vec())
        }
    }

    fn one_block(args: &RowArgs<f32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
        let mut gpu = *context.gpu;
        gpu.max_grid_dim[0] = 1;
        ScanDirection::Reverse.kernel().plan(
            args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: context.function,
            },
        )
    }

    struct Fixture<'a> {
        device: &'a Device,
        rows: usize,
        cols: usize,
        input_offset: usize,
        output_offset: usize,
        plan: Option<ScanPlan>,
    }
    impl Fixture<'_> {
        async fn execute(&self, values: &[f32], direction: ScanDirection, scratch: &mut Buffer) -> Result<Vec<f32>> {
            let mut source = vec![f32::from_bits(POISON); GUARD + self.input_offset];
            source.extend_from_slice(values);
            source.extend_from_slice(&[f32::from_bits(POISON); GUARD]);
            let source = Buffer::copy(&source, self.device)?;
            let begin = GUARD + self.output_offset;
            let end = begin + values.len();
            let mut output = Buffer::copy(&vec![f32::from_bits(POISON); end + GUARD], self.device)?;
            source.read(|src| {
                output.write(|dst| {
                    scratch.write(|tmp| -> Result<()> {
                        // SAFETY: pointers remain guarded through enqueue and cover
                        // disjoint initialized extents. Both partition passes use the
                        // same live scratch in order, with the production part grid.
                        unsafe {
                            let src = (src as *const f32).add(GUARD + self.input_offset);
                            let dst = (dst as *mut f32).add(begin);
                            let tmp = (tmp as *mut f32).add(GUARD);
                            if let Some(plan) = self.plan {
                                for (entry, args) in plan.bind(src, dst, tmp, direction) {
                                    self.device.launch(&REDUCE, &entry, &args, &())?;
                                }
                            } else {
                                let original = direction.kernel();
                                // Same packet/body and 512-thread contract, with one
                                // owning block to exercise the row grid-stride loop.
                                let entry = TypedKernel::from_raw(original.code(), Some(one_block));
                                let args = RowArgs {
                                    source: Global::new(src),
                                    output: Global::new_mut(dst),
                                    rows: self.rows as u64,
                                    cols: self.cols as u64,
                                };
                                let LaunchDecision::Run(plan) = self.device.launch(&REDUCE, &entry, &args, &())? else {
                                    panic!("nonempty row scan")
                                };
                                assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
                                assert_eq!(plan.config.workgroup_size, [512, 1, 1]);
                            }
                        }
                        Ok(())
                    })
                })
            })?;
            let output = output.download().await?;
            assert!(
                output[..begin]
                    .iter()
                    .chain(&output[end..])
                    .all(|v| v.to_bits() == POISON)
            );
            let scratch = scratch.download().await?;
            assert!(
                scratch[..GUARD]
                    .iter()
                    .chain(&scratch[scratch.len() - GUARD..])
                    .all(|v| v.to_bits() == POISON)
            );
            Ok(output[begin..end].to_vec())
        }
    }

    fn same(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            if b.is_nan() {
                assert!(a.is_nan(), "NaN at {i}");
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "native reverse at {i}: {a} vs {b}");
            }
        }
    }

    pub(super) async fn check(device: Device) -> Result<()> {
        let gpu = device.with_module(&REDUCE, |rt| rt.module_gpu())?;
        for (rows, cols) in [(17, 1025), (1, 2048), (1, 2049), (1, 10241), (1, 12289)] {
            let mut facts = gpu;
            if cols == 12289 {
                facts.multiprocessor_count = 2;
            }
            let plan = ScanPlan::new(rows, cols, Some(&facts));
            let scratch_len = plan.map_or(0, |p| p.scratch_len()) + 2 * GUARD;
            for (input_offset, output_offset) in [(0, 0), (0, 1), (1, 0), (1, 3), (3, 1), (3, 3)] {
                let fixture = Fixture {
                    device: &device,
                    rows,
                    cols,
                    input_offset,
                    output_offset,
                    plan,
                };
                let mut reverse_scratch = Buffer::copy(&vec![f32::from_bits(POISON); scratch_len], &device)?;
                let mut forward_scratch = Buffer::copy(&vec![f32::from_bits(POISON); scratch_len], &device)?;
                for pass in 0..3 {
                    let mut values = (0..rows * cols)
                        .map(|i| match pass {
                            0 => ((i * 13 + 7) % 31) as f32 / 32. - 15. / 32.,
                            1 => match i % 257 {
                                0 => 1048576.,
                                2 => -1048576.,
                                _ => (i % 19) as f32 * 0.0137 - 0.1,
                            },
                            _ => {
                                if i % 2 == 0 {
                                    -0.
                                } else {
                                    0.
                                }
                            }
                        })
                        .collect::<Vec<_>>();
                    if pass == 2 {
                        values[cols - 129] = f32::INFINITY;
                        values[cols - 257] = f32::NEG_INFINITY;
                        values[0] = f32::NAN;
                    }
                    let reversed = values
                        .chunks_exact(cols)
                        .flat_map(|row| row.iter().rev().copied())
                        .collect::<Vec<_>>();
                    let forward = fixture
                        .execute(&reversed, ScanDirection::Forward, &mut forward_scratch)
                        .await?;
                    let expected = forward
                        .chunks_exact(cols)
                        .flat_map(|row| row.iter().rev().copied())
                        .collect::<Vec<_>>();
                    let actual = fixture
                        .execute(&values, ScanDirection::Reverse, &mut reverse_scratch)
                        .await?;
                    same(&actual, &expected);
                    same(&reverse_scratch.download().await?, &forward_scratch.download().await?);
                    if pass == 0 {
                        for (input, output) in values.chunks_exact(cols).zip(actual.chunks_exact(cols)) {
                            let mut suffix = 0f64;
                            for (&x, &y) in input.iter().zip(output).rev() {
                                suffix += f64::from(x);
                                assert_eq!(f64::from(y), suffix);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
