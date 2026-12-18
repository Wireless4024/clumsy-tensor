//! Downstream native TensorOperation with its own shape-changing VJP, no builtins.
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    TypedKernel,
    memory::Global,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    GradientSink,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
    WriteMode,
    kernel::Kernel,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    FloatConstants,
    GradientSpec,
    OutputSpec,
    StorageFormat,
    Tensor,
    TensorElement,
    TensorMut,
    ValueSpec,
};
use independent_kernel::{
    DecodeArgs,
    RowArgs,
    RowBackwardArgs,
    ScratchArgs,
};
use std::{
    cell::Cell,
    rc::Rc,
};
static MODULE: std::sync::LazyLock<clumsy_kernels::Module> =
    std::sync::LazyLock::new(|| clumsy_kernels::include_module!("external"));
// Observation-only debugger boundary; no tracing dependency or device timer.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn external_tensor_phase(phase: u32) {
    std::hint::black_box(phase);
}

trait Value: TensorElement + FloatConstants + std::fmt::Debug + PartialEq {
    const FORWARD: TypedKernel<RowArgs<Self>>;
    const BACKWARD: TypedKernel<RowBackwardArgs<Self>>;
    fn from_number(value: f64) -> Self;
}
impl Value for f32 {
    const FORWARD: TypedKernel<RowArgs<Self>> = independent_kernel::external_rows_f32::TYPED;
    const BACKWARD: TypedKernel<RowBackwardArgs<Self>> = independent_kernel::external_rows_backward_f32::TYPED;
    fn from_number(value: f64) -> Self {
        value as f32
    }
}
impl Value for f64 {
    const FORWARD: TypedKernel<RowArgs<Self>> = independent_kernel::external_rows_f64::TYPED;
    const BACKWARD: TypedKernel<RowBackwardArgs<Self>> = independent_kernel::external_rows_backward_f64::TYPED;
    fn from_number(value: f64) -> Self {
        value
    }
}
struct RowSquares<T> {
    gain: T,
    calls: Rc<Cell<usize>>,
}
struct Rule<T> {
    gain: T,
    input: Saved,
    calls: Rc<Cell<usize>>,
}
impl<T: Value> Operation for RowSquares<T> {
    const KEY: &'static str = "example.row-squared-norm";
    const INPUTS: &'static [&'static str] = &["values"];
}
macro_rules! config {
    ($ty:ty) => {
        impl clumsy_compute::ops::OperationConfig for RowSquares<$ty> {
            type Config = $ty;
            type Error = std::convert::Infallible;
            fn config(&self) -> $ty {
                self.gain
            }
            fn from_config(gain: $ty) -> std::result::Result<Self, Self::Error> {
                Ok(Self {
                    gain,
                    calls: Rc::new(Cell::new(0)),
                })
            }
        }
    };
}
config!(f32);
config!(f64);
impl<T: Value> TensorOperation<1, 1> for RowSquares<T> {
    type Output = Tensor;
    type Backward = Rule<T>;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        ensure!(
            x.format == StorageFormat::Dense(T::DTYPE) && x.layout.rank() == 2,
            "row squared norm needs a matching dense rank-two value"
        );
        ensure!(
            g.as_ref().is_none_or(|g| g.dtype() == T::DTYPE),
            "row squared norm cotangent type mismatch"
        );
        if x.owner != Device::Cpu && !x.layout.is_empty() {
            let args = RowArgs {
                source: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: x.layout.dim(0) as u64,
                cols: x.layout.dim(1) as u64,
                row_stride: x.layout.stride(0) as u64,
                col_stride: x.layout.stride(1) as u64,
                gain: self.gain,
            };
            x.owner.plan(&MODULE, &T::FORWARD, &args, &())?;
            if g.is_some() {
                let args = RowBackwardArgs {
                    source: args.source,
                    gradient: Global::new(core::ptr::null()),
                    output: args.output,
                    rows: args.rows,
                    cols: args.cols,
                    row_stride: args.row_stride,
                    col_stride: args.col_stride,
                    gradient_stride: 1,
                    gain: self.gain,
                    add: 0,
                };
                x.owner.plan(&MODULE, &T::BACKWARD, &args, &())?;
            }
        }
        let shape = [x.layout.dim(0)];
        Ok([OutputSpec {
            value: ValueSpec::dense::<T>(&shape, x.owner.clone())?,
            cotangent: Some(GradientSpec::dense::<T>(&shape, x.owner.clone())?),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Rule<T>>> {
        let owner = x.device().to_owned();
        let rows = x.layout().dim(0);
        let cols = x.layout().dim(1);
        // The entry initializes every row, including nonempty empty contractions.
        let [output] = unsafe {
            Kernel::new(&owner, &MODULE, &T::FORWARD)
                .allocate(
                    &[x],
                    [ValueSpec::dense::<T>(&[rows], owner.clone())?],
                    &[],
                    &(),
                    |a, b, _| {
                        Ok(RowArgs {
                            source: Global::new(a[0].dense()?),
                            output: Global::new_mut(b[0].dense()?),
                            rows: rows as u64,
                            cols: cols as u64,
                            row_stride: a[0].layout().stride(0) as u64,
                            col_stride: a[0].layout().stride(1) as u64,
                            gain: self.gain,
                        })
                    },
                )
                .await?
        };
        cx.finish(output, |save| {
            Ok(Rule {
                gain: self.gain,
                input: save.input(0)?,
                calls: self.calls,
            })
        })
    }
}
impl<T: Value> Vjp<1, 1> for Rule<T> {
    async fn write_gradients(
        &self,
        cx: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        if !sink.needed::<1>()?[0] {
            return sink.contribute(0, Contribution::Unrequested).await;
        }
        let Some(g) = g else {
            return sink.contribute(0, Contribution::Zero).await;
        };
        let x = cx.value(&self.input)?;
        let owner = x.device().to_owned();
        sink.write(0, async |target, mode| {
            // The native VJP writes directly into the engine's initialized buffer.
            unsafe {
                Kernel::new(&owner, &MODULE, &T::BACKWARD)
                    .write_into(&[&x, g], &mut [target], &[], &(), |a, b, _| {
                        Ok(RowBackwardArgs {
                            source: Global::new(a[0].dense()?),
                            gradient: Global::new(a[1].dense()?),
                            output: Global::new_mut(b[0].dense()?),
                            rows: x.layout().dim(0) as u64,
                            cols: x.layout().dim(1) as u64,
                            row_stride: x.layout().stride(0) as u64,
                            col_stride: x.layout().stride(1) as u64,
                            gradient_stride: g.layout().stride(0) as u64,
                            gain: self.gain,
                            add: u32::from(matches!(mode, WriteMode::Add)),
                        })
                    })
                    .await
            }
        })
        .await
    }
}
async fn read<T: Value>(x: &Tensor) -> Result<Vec<T>> {
    Ok(x.detach().to_device(&Device::Cpu).await?.as_slice::<T>()?.to_vec())
}
async fn rows<T: Value>(device: &Device) -> Result<()> {
    for (rows, cols, strides) in [
        (3, 5, [17, 2]),
        (2, 257, [520, 2]),
        (2, 4, [0, 0]),
        (0, 4, [4, 1]),
        (2, 0, [0, 0]),
    ] {
        let layout = DynLayout::strided(&[rows, cols], &strides)?;
        let values = (0..layout.span_elements() + 3)
            .map(|i| ((i % 9) as f64 - 4.) * 0.25)
            .collect::<Vec<_>>();
        let backing = Tensor::from_slice_on(
            &values.iter().copied().map(T::from_number).collect::<Vec<_>>(),
            &[values.len()],
            device,
        )
        .await?;
        let x = backing.view(layout, 2)?;
        let x = x.with_grad()?;
        let calls = Rc::new(Cell::new(0));
        let op = RowSquares {
            gain: T::from_number(0.5),
            calls: calls.clone(),
        };
        let observe = T::DTYPE == clumsy_tensor::DType::F32 && rows == 3;
        if observe {
            external_tensor_phase(1);
        }
        let output = api::invoke(op, std::array::from_ref(&x)).await?;
        if observe {
            external_tensor_phase(0);
        }
        let want = (0..rows)
            .map(|r| {
                T::from_number(
                    0.5 * (0..cols)
                        .map(|c| values[2 + r * strides[0] + c * strides[1]].powi(2))
                        .sum::<f64>(),
                )
            })
            .collect::<Vec<_>>();
        ensure!(read::<T>(&output).await? == want, "external forward mismatch");
        {
            let seed_values = (0..rows).map(|i| if i % 2 == 0 { 2. } else { -1. }).collect::<Vec<_>>();
            let seed = Tensor::from_slice_on(
                &seed_values.iter().copied().map(T::from_number).collect::<Vec<_>>(),
                &[rows],
                device,
            )
            .await?;
            if observe {
                external_tensor_phase(3);
            }
            let mut store = backward(&output, Some(&seed), BackwardMode::Detached).await?;
            if observe {
                external_tensor_phase(0);
            }
            let expected = (0..rows)
                .flat_map(|r| {
                    let values = &values;
                    let seeds = &seed_values;
                    (0..cols).map(move |c| T::from_number(values[2 + r * strides[0] + c * strides[1]] * seeds[r]))
                })
                .collect::<Vec<_>>();
            let dx = store.get(&x)?.unwrap().clone();
            ensure!(read::<T>(&dx).await? == expected, "external VJP mismatch");
            store.reset();
            if observe {
                external_tensor_phase(2);
            }
            store.accumulate(&output, Some(&seed)).await?;
            if observe {
                external_tensor_phase(0);
            }
            ensure!(
                dx.shares_storage(store.get(&x)?.unwrap()),
                "VJP replaced its destination"
            );
            store.accumulate(&output, Some(&seed)).await?;
            let twice = (0..rows)
                .flat_map(|r| {
                    let values = &values;
                    let seeds = &seed_values;
                    (0..cols).map(move |c| T::from_number(2. * values[2 + r * strides[0] + c * strides[1]] * seeds[r]))
                })
                .collect::<Vec<_>>();
            ensure!(
                read::<T>(store.get(&x)?.unwrap()).await? == twice && calls.get() == 3,
                "VJP accumulation/callback mismatch"
            );
        }
        ensure!(
            read::<T>(&backing).await? == values.iter().copied().map(T::from_number).collect::<Vec<_>>(),
            "source changed"
        );
    }
    Ok(())
}
async fn extra_bindings(device: &Device, selector: clumsy_tensor::DeviceSelector) -> Result<()> {
    // Input and scratch leave scope before readback; ordinary allocation owners
    // retain correct stream completion/free behavior, with no new wait handle.
    let [y] = {
        let x = Tensor::from_slice_on(&(0..257u32).collect::<Vec<_>>(), &[257], device).await?;
        unsafe {
            Kernel::new(device, &MODULE, &independent_kernel::external_scratch::TYPED)
                .allocate(
                    &[&x],
                    [ValueSpec::dense::<u32>(&[257], device.clone())?],
                    &[257 * 4],
                    &(),
                    |a, b, s| {
                        Ok(ScratchArgs {
                            source: Global::new(a[0].dense()?),
                            output: Global::new_mut(b[0].dense()?),
                            scratch: Global::new_mut(s[0].pointer()?),
                            len: 257,
                        })
                    },
                )
                .await?
        }
    };
    ensure!(
        y.to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?
            .iter()
            .copied()
            .eq(3..260),
        "scratch/drop mismatch"
    );
    let blocks = [
        clumsy_compute::encoding::Q8_0 {
            scale: clumsy_tensor::F16::from_f32(0.5),
            codes: [2; 32],
        },
        clumsy_compute::encoding::Q8_0 {
            scale: clumsy_tensor::F16::from_f32(2.),
            codes: [3; 32],
        },
    ];
    let x = clumsy_tensor::quantized::from_blocks(&blocks, device)
        .await?
        .view(DynLayout::contiguous([4])?, 30)?;
    let [y] = unsafe {
        Kernel::new(device, &MODULE, &independent_kernel::external_decode::TYPED)
            .allocate(
                &[&x],
                [ValueSpec::dense::<f32>(&[4], device.clone())?],
                &[],
                &(),
                |a, b, _| {
                    ensure!(
                        a[0].dense::<f32>().is_err() && a[0].num_bytes() == size_of_val(&blocks),
                        "encoded binding lost its physical format"
                    );
                    Ok(DecodeArgs {
                        source: Global::new(a[0].encoded()?),
                        output: Global::new_mut(b[0].dense()?),
                        offset: a[0].logical_offset() as u64,
                        len: 4,
                    })
                },
            )
            .await?
    };
    ensure!(
        read::<f32>(&y).await? == [1., 1., 6., 6.],
        "encoded logical origin mismatch"
    );
    let missing = clumsy_kernels::Module::new("absent");
    let invoked = Cell::new(false);
    let [empty] = unsafe {
        Kernel::new(device, &missing, &independent_kernel::external_scratch::TYPED)
            .allocate(
                &[],
                [ValueSpec::dense::<u32>(&[0], device.clone())?],
                &[1024],
                &(),
                |_, _, _| {
                    invoked.set(true);
                    anyhow::bail!("empty binding ran")
                },
            )
            .await?
    };
    ensure!(
        empty.numel() == 0 && !invoked.get(),
        "empty kernel needs an image or scratch"
    );
    let mut output = TensorMut::from_slice_on(&[7f32; 4], &[4], device).await?;
    let alias = output.to_tensor();
    ensure!(
        unsafe {
            Kernel::new(device, &MODULE, &independent_kernel::external_scratch::TYPED)
                .write_into(&[&alias], &mut [&mut output], &[], &(), |_, _, _| {
                    invoked.set(true);
                    anyhow::bail!("alias binding ran")
                })
                .await
        }
        .is_err(),
        "aliased input/output was accepted"
    );
    ensure!(!invoked.get(), "alias rejected too late");
    if *device != Device::Cpu {
        let other = selector.open()?;
        ensure!(
            !device.same_device(&other),
            "independent contexts unexpectedly share execution identity"
        );
        let foreign = Tensor::from_slice_on::<u32>(&[], &[0], &other).await?;
        ensure!(
            unsafe {
                Kernel::new(device, &missing, &independent_kernel::external_scratch::TYPED)
                    .allocate(
                        &[&foreign],
                        [ValueSpec::dense::<u32>(&[0], device.clone())?],
                        &[],
                        &(),
                        |_, _, _| {
                            invoked.set(true);
                            anyhow::bail!("foreign owner bound")
                        },
                    )
                    .await
            }
            .is_err(),
            "same ordinal bypassed the owner check"
        );
        ensure!(
            unsafe {
                Kernel::new(device, &missing, &independent_kernel::external_scratch::TYPED)
                    .allocate(
                        &[],
                        [ValueSpec::dense::<u32>(&[1], device.clone())?],
                        &[],
                        &(),
                        |_, _, _| {
                            invoked.set(true);
                            anyhow::bail!("missing module bound")
                        },
                    )
                    .await
            }
            .is_err(),
            "nonempty output ran without a module"
        );
        ensure!(!invoked.get(), "owner/module rejection happened after binding");
    }
    Ok(())
}
async fn capture(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], device).await?;
    let x = x.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("x", &x)?;
        api::invoke(
            RowSquares {
                gain: 0.5f32,
                calls: calls.clone(),
            },
            std::array::from_ref(&x),
        )
        .await
    })
    .await?;
    ensure!(
        captured.trace.nodes.len() == 1,
        "custom native capture recorded internal operations"
    );
    ensure!(
        read::<f32>(&captured.output).await? == [2.5, 12.5],
        "captured forward differs"
    );
    {
        let seed = Tensor::from_slice_on(&[1f32; 2], &[2], device).await?;
        let gradients = backward(&captured.output, Some(&seed), BackwardMode::Detached).await?;
        ensure!(
            read::<f32>(gradients.get(&x)?.unwrap()).await? == [1., 2., 3., 4.] && calls.get() == 1,
            "captured custom VJP disconnected"
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    clumsy_runtime::block_on(run())
}
async fn run() -> Result<()> {
    let selection = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let selector: clumsy_tensor::DeviceSelector = selection.parse()?;
    let directory = std::env::args_os().nth(2);
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let device = if let Some(directory) = directory {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
        ensure!(
            !images.is_empty() && images.iter().all(|image| image.module == "data"),
            "this fixture accepts only the Tensor data service images"
        );
        selector.open_with_images(images)?
    } else {
        ensure!(
            selector == clumsy_tensor::DeviceSelector::Cpu,
            "native graph backward needs Tensor fill/copy services; pass their data-image directory as the second argument"
        );
        selector.open()?
    };
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let device = {
        ensure!(directory.is_none(), "runtime images need a native backend feature");
        selector.open()?
    };
    ensure!(
        clumsy_kernels::catalogue::with_variant(&MODULE, clumsy_kernels::BackendKey::CUDA, |id, _| id.is_none()),
        "external module entered the builtin catalogue"
    );
    ensure!(
        clumsy_kernels::MODULES.iter().all(|module| {
            [clumsy_kernels::BackendKey::CUDA, clumsy_kernels::BackendKey::HIP]
                .into_iter()
                .all(|backend| {
                    clumsy_kernels::catalogue::with_variant(module, backend, |_, variant| {
                        variant.is_none_or(|variant| variant.ptx().is_none() && variant.hsaco().is_empty())
                    })
                })
        }),
        "unexpected builtin images"
    );
    rows::<f32>(&device).await?;
    rows::<f64>(&device).await?;
    extra_bindings(&device, selector).await?;
    if device == Device::Cpu {
        let x = Tensor::from_slice(&[1f64, 2., -3., 0.5, 2.5, -1.], &[2, 3])?;
        let seed = Tensor::from_slice(&[2f64, -0.5], &[2])?;
        let report = api::gradcheck::check(
            || RowSquares {
                gain: 0.5f64,
                calls: Rc::new(Cell::new(0)),
            },
            &[x],
            &[seed],
            Default::default(),
        )
        .await?;
        ensure!(
            report.checked_elements == 6,
            "external gradient checker did not exercise the full logical domain"
        );
    }
    capture(&device).await?;
    device.synchronize().await?;
    println!("DOWNSTREAM_TENSOR_PASS backend={selection} shape_changing=f32,f64 embedded_builtin_images=0");
    Ok(())
}
