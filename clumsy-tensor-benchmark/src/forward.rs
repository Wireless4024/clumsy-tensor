//! Forward arity, reduction, data and indexing fixtures. Production packets own binding/launch selection;
//! execution::Protocol owns timing for every recipe, including legacy add.
use crate::{
    execution::Protocol,
    records::{
        asset,
        hash_bytes,
    },
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    VectorElement,
    memory::Global,
    ops::*,
};
use clumsy_kernels::binary;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_kernels::ternary::WhereArgs;
use clumsy_kernels::ternary::WhereKernel;
use clumsy_kernels::ternary::fma::FmaArgs;
use clumsy_kernels::ternary::fma::FmaKernel;
use clumsy_kernels::unary;
use clumsy_kernels::unary::UnaryKernel;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Rng,
    Tensor,
    TensorElement,
    TensorMut,
    operation::kernel::Kernel,
};
use clumsy_tensor_benchmark::{
    Case,
    Dtype,
    Layout,
    Mode,
    Operation,
    Role,
};
use serde_json::{
    Value,
    json,
};

type Assets<'a> = Option<&'a std::path::Path>;
pub async fn run(case: &Case, device: &Device, mode: Mode, protocol: &Protocol, assets: Assets<'_>) -> Result<Value> {
    macro_rules! dispatch {
        ($ty:ty) => {{
            macro_rules! u {
                ($op:expr) => {
                    unary::<$ty, _>(case, device, mode, protocol, assets, $op).await
                };
            }
            macro_rules! b {
                ($out:ty,$op:expr) => {
                    binary::<$ty, $out, _>(case, device, mode, protocol, assets, $op).await
                };
            }
            match case.operation {
                Operation::Identity => u!(Identity),
                Operation::Abs => u!(Abs),
                Operation::Neg => u!(Neg),
                Operation::Relu => u!(Relu),
                Operation::Sign => u!(Sign),
                Operation::Ceil => u!(Ceil),
                Operation::Floor => u!(Floor),
                Operation::Round => u!(Round::default()),
                Operation::Sqr => u!(Sqr),
                Operation::Cube => u!(Cube),
                Operation::Sqrt => u!(Sqrt::default()),
                Operation::Rsqrt => u!(Rsqrt::default()),
                Operation::Recip => u!(Recip::default()),
                Operation::Exp => u!(Exp),
                Operation::Log => u!(Log),
                Operation::Sin => u!(Sin),
                Operation::Cos => u!(Cos),
                Operation::Sigmoid => u!(Sigmoid::default()),
                Operation::Silu => u!(Silu::default()),
                Operation::Gelu => u!(Gelu::default()),
                Operation::Tanh => u!(Tanh::default()),
                Operation::Erf => u!(Erf),
                Operation::Normcdf => u!(NormCdf),
                Operation::Elu => u!(Elu(1.25 as $ty)),
                Operation::Affine => u!(Affine {
                    mul: 1.25 as $ty,
                    add: -0.25 as $ty
                }),
                Operation::Uadd => u!(UAdd(0.25 as $ty)),
                Operation::Usub => u!(USub(0.25 as $ty)),
                Operation::Umul => u!(UMul(1.25 as $ty)),
                Operation::Udiv => u!(UDiv(1.25 as $ty)),
                Operation::Powf => u!(UPowf(1.75 as $ty)),
                Operation::Powi => u!(UPowi(5)),
                Operation::Sub => b!($ty, Sub),
                Operation::Mul => b!($ty, Mul),
                Operation::Div => b!($ty, Div::default()),
                Operation::Maximum => b!($ty, Maximum),
                Operation::Minimum => b!($ty, Minimum),
                Operation::Equal => b!(u8, Equal),
                Operation::NotEqual => b!(u8, NotEqual),
                Operation::Less => b!(u8, Less),
                Operation::LessEqual => b!(u8, LessEqual),
                Operation::Greater => b!(u8, Greater),
                Operation::GreaterEqual => b!(u8, GreaterEqual),
                Operation::Fma => fma::<$ty>(case, device, mode, protocol, assets).await,
                Operation::WhereU8 => selection::<$ty, u8>(case, device, mode, protocol, assets).await,
                Operation::WhereU16 => selection::<$ty, u16>(case, device, mode, protocol, assets).await,
                Operation::WhereU32 => selection::<$ty, u32>(case, device, mode, protocol, assets).await,
                Operation::WhereI64 => selection::<$ty, i64>(case, device, mode, protocol, assets).await,
                Operation::SumAll | Operation::SumRows | Operation::SumColumns => {
                    sum::<$ty>(case, device, mode, protocol, assets).await
                }
                Operation::Min | Operation::Max | Operation::Argmin | Operation::Argmax => {
                    extreme::<$ty>(case, device, mode, protocol, assets).await
                }
                Operation::Softmax => softmax::<$ty>(case, device, mode, protocol, assets).await,
                Operation::RmsNorm | Operation::LayerNorm => {
                    normalize::<$ty>(
                        case,
                        device,
                        mode,
                        protocol,
                        assets,
                        case.parameters()["eps"].as_f64().unwrap() as $ty,
                    )
                    .await
                }
                Operation::CrossEntropy => cross_entropy::<$ty>(case, device, mode, protocol, assets).await,
                Operation::Sort | Operation::Argsort => sort::<$ty>(case, device, mode, protocol, assets).await,
                Operation::Copy => copy::<$ty>(case, device, mode, protocol, assets).await,
                Operation::Fill => fill::<$ty>(case, device, mode, protocol, assets, 1.25 as $ty).await,
                Operation::IndexSelect
                | Operation::Gather
                | Operation::Scatter
                | Operation::ScatterAdd
                | Operation::IndexAdd => indexing::<$ty>(case, device, mode, protocol, assets).await,
                Operation::Add => unreachable!("legacy add recipe"),
            }
        }};
    }
    match case.dtype {
        Dtype::F32 => dispatch!(f32),
        Dtype::F64 => dispatch!(f64),
    }
}
trait Element: TensorElement + VectorElement<16> + VectorElement<32> + VectorElement<64> + Default {
    fn from_number(value: i32) -> Self;
}
impl Element for f32 {
    fn from_number(value: i32) -> Self {
        value as Self
    }
}
impl Element for f64 {
    fn from_number(value: i32) -> Self {
        value as Self
    }
}
struct Input {
    name: &'static str,
    tensor: Tensor,
    backing: usize,
}
fn backing_shape(case: &Case, layout: Layout) -> Result<Vec<usize>> {
    let shape = case.shape()?;
    Ok(match layout {
        Layout::Contiguous => shape,
        Layout::Transpose => vec![shape[1], shape[0]],
        Layout::Stride2 => vec![case.elements * 2],
        Layout::RowBroadcast => vec![shape[1]],
    })
}
fn view(tensor: Tensor, case: &Case, layout: Layout) -> Result<Tensor> {
    let shape = case.shape()?;
    Ok(match layout {
        Layout::Contiguous => tensor,
        Layout::Transpose => tensor.permute(&[1, 0])?,
        Layout::Stride2 => {
            let strides = DynLayout::contiguous(&shape)?
                .strides()
                .map(|stride| stride * 2)
                .collect::<Vec<_>>();
            tensor.view(DynLayout::strided(&shape, &strides)?, 1)?
        }
        Layout::RowBroadcast => tensor.view(DynLayout::strided(&shape, &[0, 1])?, 0)?,
    })
}
async fn input<T: Element>(
    case: &Case,
    device: &Device,
    rng: &Rng,
    name: &'static str,
    layout: Layout,
    range: (f64, f64),
    grid: Option<usize>,
) -> Result<Input> {
    let shape = backing_shape(case, layout)?;
    let backing = shape.iter().product();
    let tensor = if let Some(period) = grid {
        let data = (0..backing)
            .map(|i| T::from_number((i % period) as i32 - 3))
            .collect::<Vec<_>>();
        Tensor::from_slice_on(&data, &shape, device).await?
    } else {
        rng.uniform(&shape, case.dtype.tensor(), device, range.0, range.1)
            .await?
            .into_tensor()
    };
    Ok(Input {
        name,
        tensor: view(tensor, case, layout)?,
        backing,
    })
}
async fn metadata(values: &[u8], device: &Device) -> Result<Option<Tensor>> {
    if values.is_empty() {
        Ok(None)
    } else {
        Ok(Some(Tensor::from_slice_on(values, &[values.len()], device).await?))
    }
}
async fn indexing<T: Element + clumsy_kernels::indexing::arguments::IndexValue>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value>
where
    i64: clumsy_kernels::indexing::arguments::IndexKernel<T>,
{
    use clumsy_kernels::indexing::PreparedIndex;
    let axis = case.axis.unwrap();
    let shape = case.index_shape()?;
    let count = shape.iter().product::<usize>();
    let op = case.operation.index_op().unwrap();
    let source_shape = case.index_source_shape()?;
    let source_count = source_shape.iter().product::<usize>();
    let mut source_case = case.clone();
    if op.updates() {
        source_case.elements = source_count;
        source_case.columns = Some(source_shape[1]);
    }
    let rng = Rng::new(case.seed);
    let source = input::<T>(
        &source_case,
        device,
        &rng,
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let base = if op.updates() {
        Some(input::<T>(case, device, &rng, "base", case.layout, case.operation.domain(), None).await?)
    } else {
        None
    };
    // Indices are valid by construction. Reads repeat positions; updates write
    // unique destinations and leaves part of each base lane untouched.
    let values = case.index_values()?;
    let indices = Input {
        name: "indices",
        tensor: Tensor::from_slice_on(&values, &shape, device).await?,
        backing: count,
    };
    let recipe = PreparedIndex::new(
        op,
        source.tensor.layout(),
        indices.tensor.layout(),
        base.as_ref().map(|v| v.tensor.layout()),
        axis,
    )?;
    let metadata = Tensor::from_slice_on(recipe.metadata(), &[recipe.metadata().len()], device).await?;
    let mut output = TensorMut::full(T::default(), &case.output_shape()?, device).await?;
    let entry = recipe.kernel::<i64, T>();
    let kernel = Kernel::new(device, &clumsy_kernels::INDEXING, &entry);
    #[cfg(feature = "cuda")]
    if count != 0
        && op.updates()
        && let Device::Cuda(device) = device
    {
        let shared = clumsy_kernels::indexing::operations::SCATTER_SHARED_BYTES
            .min(device.gpu().shared_bytes_per_workgroup_optin);
        device.set_max_dynamic_shared_bytes(&clumsy_kernels::INDEXING, &entry, shared)?;
    }
    let mut inputs = vec![&source.tensor, &indices.tensor, &metadata];
    if let Some(base) = &base {
        inputs.push(&base.tensor);
    }
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel.prepare_pair_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
            let base = if base.is_some() {
                inputs[3].dense::<T>()?
            } else {
                std::ptr::null()
            };
            let (first, second) = recipe.passes(
                recipe
                    .bind(
                        inputs[0].dense::<T>()?,
                        inputs[1].dense::<i64>()?,
                        base,
                        outputs[0].dense::<T>()?,
                    )
                    .with_metadata(inputs[2].dense::<u64>()?),
            );
            Ok(clumsy_compute::Passes::new(first, second))
        })?
    };
    let logical_bytes = if base.is_some() {
        case.elements * 2 * case.dtype.bytes()
            + source_count * case.dtype.bytes() * if case.operation == Operation::Scatter { 2 } else { 3 }
            + count * 8
    } else {
        case.elements * (2 * case.dtype.bytes() + 8)
    };
    let mut result = protocol
        .execute(&mut prepared, device, mode, logical_bytes as u64)
        .await?;
    result["entrypoint"] = json!(entry.name());
    drop(prepared);
    let mut saved = vec![source, indices];
    if let Some(base) = base {
        saved.push(base);
    }
    finish(case, device, mode, assets, &saved, output.as_tensor(), result).await
}
async fn fill<T: Element + clumsy_kernels::data::arguments::StoredWord>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
    value: T,
) -> Result<Value> {
    let mut output = TensorMut::full(T::default(), &case.shape()?, device).await?;
    let entry = <T::Word as clumsy_kernels::data::arguments::FillKernel>::KERNEL;
    let kernel = Kernel::new(device, &clumsy_kernels::DATA, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[], &mut outputs, &[], &(), |_, outputs, _| {
                Ok(clumsy_kernels::data::arguments::FillArgs::new(
                    outputs[0].dense::<T>()?,
                    case.elements,
                    value,
                ))
            })
            .await?
    };
    let result = protocol
        .execute(
            &mut prepared,
            device,
            mode,
            case.elements as u64 * case.dtype.bytes() as u64,
        )
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &[], output.as_tensor(), result).await
}
async fn copy<T>(case: &Case, device: &Device, mode: Mode, protocol: &Protocol, assets: Assets<'_>) -> Result<Value>
where
    T: Element + clumsy_kernels::data::arguments::Stored,
{
    use clumsy_kernels::data::{
        PreparedCopy,
        arguments::BoundCopyArgs,
    };
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let recipe = PreparedCopy::<T>::new(input.tensor.layout())?;
    let metadata = metadata(recipe.metadata(), device).await?;
    let mut output = TensorMut::full(T::default(), &case.shape()?, device).await?;
    let mut inputs = vec![&input.tensor];
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    macro_rules! launch {
        ($variant:ident,$args:ident) => {{
            let entry = $args.kernel();
            let kernel = Kernel::new(device, &clumsy_kernels::DATA, &entry);
            let mut prepared = unsafe {
                kernel
                    .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
                        let args = recipe
                            .bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?)
                            .with_metadata(if metadata.is_some() {
                                inputs[1].dense::<u8>()?
                            } else {
                                std::ptr::null()
                            });
                        match args {
                            BoundCopyArgs::$variant(args) => Ok(args),
                            _ => unreachable!("copy layout changed during binding"),
                        }
                    })
                    .await?
            };
            protocol
                .execute(
                    &mut prepared,
                    device,
                    mode,
                    case.elements as u64 * 2 * case.dtype.bytes() as u64,
                )
                .await?
        }};
    }
    let result = match recipe.bind(std::ptr::null(), std::ptr::null_mut()) {
        BoundCopyArgs::Flat(args) => launch!(Flat, args),
        BoundCopyArgs::Inline32(args) => launch!(Inline32, args),
        BoundCopyArgs::Strided64(args) => launch!(Strided64, args),
    };
    finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
}
async fn sort<T: Element + clumsy_kernels::data::row_sort::RowSortKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    use clumsy_kernels::data::row_sort::{
        RowSortArgs,
        Sort,
    };
    let shape = case.shape()?;
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    macro_rules! launch {
        ($output:ty,$entry:expr) => {{
            let mut output = TensorMut::full(<$output>::default(), &shape, device).await?;
            let entry = $entry;
            let kernel = Kernel::new(device, &clumsy_kernels::DATA, &entry);
            let mut outputs = [&mut output];
            let mut prepared = unsafe {
                kernel
                    .prepare_into(&[&input.tensor], &mut outputs, &[], &(), |inputs, outputs, _| {
                        Ok(RowSortArgs::new(
                            inputs[0].dense::<T>()?,
                            outputs[0].dense::<$output>()?,
                            shape[0],
                            shape[1],
                            Sort::default(),
                        ))
                    })
                    .await?
            };
            let result = protocol
                .execute(&mut prepared, device, mode, case.allocation_bytes()? as u64)
                .await?;
            drop(prepared);
            finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
        }};
    }
    if case.operation == Operation::Argsort {
        launch!(u32, T::ARGSORT)
    } else {
        launch!(T, T::KEYS)
    }
}
async fn softmax<T: Element + clumsy_kernels::reduce::arguments::RowKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    use clumsy_kernels::reduce::arguments::RowArgs;
    let shape = case.shape()?;
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let mut output = TensorMut::full(T::default(), &shape, device).await?;
    let entry = T::softmax(shape[1]);
    let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[&input.tensor], &mut outputs, &[], &(), |inputs, outputs, _| {
                Ok(RowArgs {
                    source: Global::new(inputs[0].dense::<T>()?),
                    output: Global::new_mut(outputs[0].dense::<T>()?),
                    rows: shape[0] as u64,
                    cols: shape[1] as u64,
                })
            })
            .await?
    };
    let result = protocol
        .execute(&mut prepared, device, mode, (case.elements * size_of::<T>() * 2) as u64)
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
}
async fn normalize<T: Element + clumsy_kernels::reduce::arguments::RowKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
    eps: T,
) -> Result<Value> {
    use clumsy_kernels::reduce::arguments::NormArgs;
    let shape = case.shape()?;
    let layer = case.operation == Operation::LayerNorm;
    let rng = Rng::new(case.seed);
    let source = input::<T>(case, device, &rng, "input", case.layout, case.operation.domain(), None).await?;
    let weight = Input {
        name: "weight",
        tensor: rng
            .uniform(&[shape[1]], case.dtype.tensor(), device, 0.5, 1.5)
            .await?
            .into_tensor(),
        backing: shape[1],
    };
    let mut inputs = vec![source, weight];
    if layer {
        inputs.push(Input {
            name: "bias",
            tensor: rng
                .uniform(&[shape[1]], case.dtype.tensor(), device, -0.25, 0.25)
                .await?
                .into_tensor(),
            backing: shape[1],
        });
    }
    let mut output = TensorMut::full(T::default(), &shape, device).await?;
    let tensors = inputs.iter().map(|input| &input.tensor).collect::<Vec<_>>();
    let mut outputs = [&mut output];
    let result = if layer {
        let plan = clumsy_kernels::reduce::LayerNormPlan::new(shape[0], shape[1])?;
        let entry = T::LAYERNORM_MOMENTS;
        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
        let scratch_bytes = plan
            .scratch_len()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("LayerNorm scratch overflow"))?;
        let mut prepared = unsafe {
            kernel.prepare_dispatches_into(
                &tensors,
                &mut outputs,
                &[scratch_bytes],
                &(),
                |inputs, outputs, scratch| {
                    Ok(plan.bind(
                        inputs[0].dense::<T>()?,
                        inputs[1].dense::<T>()?,
                        inputs[2].dense::<T>()?,
                        outputs[0].dense::<T>()?,
                        scratch[0].pointer::<T>()?,
                        eps,
                    ))
                },
            )?
        };
        let mut result = run_bound(&mut prepared, device, mode, protocol, case.allocation_bytes()? as u64).await?;
        result["scratch_bytes"] = json!(scratch_bytes);
        result
    } else {
        let entry = T::RMSNORM;
        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
        let mut prepared = unsafe {
            kernel
                .prepare_into(&tensors, &mut outputs, &[], &(), |inputs, outputs, _| {
                    Ok(NormArgs {
                        source: Global::new(inputs[0].dense::<T>()?),
                        weight: Global::new(inputs[1].dense::<T>()?),
                        bias: Global::new(std::ptr::null()),
                        output: Global::new_mut(outputs[0].dense::<T>()?),
                        rows: shape[0] as u64,
                        cols: shape[1] as u64,
                        eps,
                    })
                })
                .await?
        };
        protocol
            .execute(&mut prepared, device, mode, case.allocation_bytes()? as u64)
            .await?
    };
    drop(tensors);
    finish(case, device, mode, assets, &inputs, output.as_tensor(), result).await
}
#[cfg(test)]
#[clumsy_tensor::test]
async fn cpu_layernorm_reports_the_passes_it_executes() -> Result<()> {
    use clumsy_kernels::reduce::arguments::RowKernel;
    let protocol = Protocol {
        warmup: 0,
        repetitions: 1,
        samples: 1,
    };
    for (dtype, first, second) in [
        (Dtype::F32, f32::LAYERNORM_VECTOR.unwrap().name(), None),
        (
            Dtype::F64,
            f64::LAYERNORM_MOMENTS.name(),
            Some(f64::LAYERNORM_AFFINE.name()),
        ),
    ] {
        let case = Case {
            operation: Operation::LayerNorm,
            dtype,
            role: Role::Contiguous,
            layout: Layout::Contiguous,
            elements: 32,
            columns: Some(8),
            axis: None,
            seed: 42,
        };
        let result = run(&case, &Device::Cpu, Mode::Correctness, &protocol, None).await?;
        assert_eq!(result["entrypoint"], first);
        assert_eq!(result["second_entrypoint"].as_str(), second);
        assert_eq!(result["status"], "passed");
    }
    Ok(())
}

async fn cross_entropy<T: Element + clumsy_kernels::reduce::cross_entropy::CrossEntropyKernel<i64>>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    use clumsy_kernels::reduce::cross_entropy::CrossEntropyArgs;
    let shape = case.shape()?;
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let labels = (0..shape[0])
        .map(|row| ((row as u64 * 17 + case.seed % shape[1] as u64) % shape[1] as u64) as i64)
        .collect::<Vec<_>>();
    let labels = Input {
        name: "labels",
        tensor: Tensor::from_slice_on(&labels, &[shape[0]], device).await?,
        backing: shape[0],
    };
    let mut output = TensorMut::full(T::default(), &[shape[0]], device).await?;
    let entry = T::FORWARD;
    let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(
                &[&input.tensor, &labels.tensor],
                &mut outputs,
                &[],
                &(),
                |inputs, outputs, _| {
                    Ok(CrossEntropyArgs {
                        logits: Global::new(inputs[0].dense::<T>()?),
                        labels: Global::new(inputs[1].dense::<i64>()?),
                        grad: Global::new(std::ptr::null()),
                        output: Global::new_mut(outputs[0].dense::<T>()?),
                        rows: shape[0] as u64,
                        cols: shape[1] as u64,
                    })
                },
            )
            .await?
    };
    let result = protocol
        .execute(&mut prepared, device, mode, case.allocation_bytes()? as u64)
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &[input, labels], output.as_tensor(), result).await
}
async fn run_bound<A: Copy>(
    prepared: &mut clumsy_tensor::operation::kernel::Prepared<'_, '_, A, ()>,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    bytes: u64,
) -> Result<Value> {
    if !matches!(device, Device::Cpu) {
        return protocol.execute(prepared, device, mode, bytes).await;
    }
    ensure!(mode == Mode::Correctness, "device timing requires a native device");
    prepared.run()?;
    let mut result = json!({"entrypoint": prepared.entry_name()});
    if let Some(second) = prepared.second_entry_name() {
        result["second_entrypoint"] = json!(second);
    }
    Ok(result)
}

async fn extreme<T: Element + clumsy_kernels::reduce::arguments::ExtremeKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let shape = case.output_shape()?;
    let recipe = clumsy_kernels::reduce::PreparedReduce::new(input.tensor.layout(), &shape)?;
    let (maximum, index) = case.operation.extreme().unwrap();
    let gpu = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => Some(device.gpu()),
        #[cfg(feature = "hip")]
        Device::Hip(device) => Some(device.gpu()),
        _ => None,
    };
    let plan = recipe.extreme_plan::<T>(gpu, index)?;
    let strict = clumsy_compute::math::STRICT_MATH;
    let axes = plan.metadata();
    let metadata = Tensor::from_slice_on(axes, &[axes.len()], device).await?;
    let mut output = if index {
        TensorMut::full(0u32, &shape, device).await?
    } else {
        TensorMut::full(T::default(), &shape, device).await?
    };
    let bytes = case.elements * size_of::<T>()
        + output.as_tensor().numel() * if index { size_of::<u32>() } else { size_of::<T>() };
    let entry = plan.kernel(maximum, strict);
    let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel.prepare_dispatches_into(
            &[&input.tensor, &metadata],
            &mut outputs,
            &[plan.scratch_bytes()],
            &(),
            |inputs, outputs, scratch| {
                let out = if index {
                    outputs[0].dense::<u32>()?.cast()
                } else {
                    outputs[0].dense::<T>()?.cast()
                };
                Ok(plan.bind(
                    inputs[0].dense::<T>()?,
                    out,
                    inputs[1].dense::<u64>()?,
                    scratch[0].pointer::<u8>()?,
                    maximum,
                    strict,
                ))
            },
        )?
    };
    let mut result = run_bound(&mut prepared, device, mode, protocol, bytes as u64).await?;
    drop(prepared);
    result["scratch_bytes"] = json!(plan.scratch_bytes());
    finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
}
#[cfg(test)]
#[clumsy_tensor::test]
async fn cpu_extrema_report_bound_entries() -> Result<()> {
    use clumsy_kernels::reduce::arguments::{
        ExtremeEntry,
        ExtremeWidth,
    };
    let simple = ExtremeEntry::SimpleIndex {
        maximum: false,
        strict: clumsy_compute::math::STRICT_MATH,
    };
    let maximum = ExtremeEntry::Value {
        maximum: true,
        width: ExtremeWidth::V1,
    };
    let protocol = Protocol {
        warmup: 0,
        repetitions: 1,
        samples: 1,
    };
    for (operation, axis, elements, entry, two_pass) in [
        (Operation::Argmin, Some(1), 64, simple, false),
        (Operation::Max, None, 1 << 20, maximum, true),
    ] {
        let case = Case {
            operation,
            dtype: Dtype::F32,
            role: Role::Contiguous,
            layout: Layout::Contiguous,
            elements,
            columns: Some(8),
            axis,
            seed: 42,
        };
        let result = run(&case, &Device::Cpu, Mode::Correctness, &protocol, None).await?;
        let entry = entry.kernel::<f32>();
        assert_eq!(result["entrypoint"], entry.name());
        assert_eq!(result["second_entrypoint"].as_str(), two_pass.then_some(entry.name()));
        assert_eq!(result["status"], "passed");
    }
    Ok(())
}

async fn sum<T: Element + clumsy_kernels::reduce::arguments::ReduceKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let shape = case.output_shape()?;
    let recipe = clumsy_kernels::reduce::PreparedReduce::new(input.tensor.layout(), &shape)?;
    let full: Option<clumsy_kernels::reduce::FullSumPlan<'_>> = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => recipe.full_sum_plan(device.gpu()),
        #[cfg(feature = "hip")]
        Device::Hip(device) => recipe.full_sum_plan(device.gpu()),
        _ => None,
    };
    let column: Option<clumsy_kernels::reduce::ColumnSumPlan> = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => recipe.column_sum_plan::<T>(device.gpu()),
        #[cfg(feature = "hip")]
        Device::Hip(device) => recipe.column_sum_plan::<T>(device.gpu()),
        _ => None,
    };
    let axes = if column.is_some() {
        &[][..]
    } else {
        full.as_ref().map_or(recipe.metadata(), |plan| plan.metadata())
    };
    let metadata = if axes.is_empty() {
        None
    } else {
        Some(Tensor::from_slice_on(axes, &[axes.len()], device).await?)
    };
    let mut output = TensorMut::full(T::default(), &shape, device).await?;
    let mut inputs = vec![&input.tensor];
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    let bytes = (case.elements + shape.iter().product::<usize>()) as u64 * case.dtype.bytes() as u64;
    let result = if let Some(plan) = full {
        let entry = T::FULL_SUM;
        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
        let scratch = if plan.scratch_len() == 0 {
            vec![]
        } else {
            vec![plan.scratch_len() * size_of::<T>()]
        };
        let mut prepared = unsafe {
            kernel.prepare_pair_into(&inputs, &mut outputs, &scratch, &(), |inputs, outputs, scratch| {
                Ok(plan.bind(
                    inputs[0].dense::<T>()?,
                    outputs[0].dense::<T>()?,
                    if metadata.is_some() {
                        inputs[1].dense::<u64>()?
                    } else {
                        std::ptr::null()
                    },
                    if scratch.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        scratch[0].pointer::<T>()?
                    },
                ))
            })?
        };
        let mut result = protocol.execute(&mut prepared, device, mode, bytes).await?;
        result["scratch_bytes"] = json!(plan.scratch_len() * size_of::<T>());
        result
    } else if let Some(plan) = column {
        let entry = T::COLUMN_SUM;
        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
        let scratch = if plan.scratch_len() == 0 {
            vec![]
        } else {
            vec![plan.scratch_len() * size_of::<T>()]
        };
        let mut prepared = unsafe {
            kernel.prepare_pair_into(&inputs, &mut outputs, &scratch, &(), |inputs, outputs, scratch| {
                Ok(plan.bind(
                    inputs[0].dense::<T>()?,
                    outputs[0].dense::<T>()?,
                    if scratch.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        scratch[0].pointer::<T>()?
                    },
                ))
            })?
        };
        let mut result = protocol.execute(&mut prepared, device, mode, bytes).await?;
        result["scratch_bytes"] = json!(plan.scratch_len() * size_of::<T>());
        result
    } else {
        let entry = T::KERNEL;
        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
        let mut prepared = unsafe {
            kernel
                .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
                    Ok(recipe
                        .bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?)
                        .with_metadata(if metadata.is_some() {
                            inputs[1].dense::<u64>()?
                        } else {
                            std::ptr::null()
                        }))
                })
                .await?
        };
        protocol.execute(&mut prepared, device, mode, bytes).await?
    };
    finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
}
async fn unary<T: Element, O: UnaryKernel<T>>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
    op: O,
) -> Result<Value> {
    let input = input::<T>(
        case,
        device,
        &Rng::new(case.seed),
        "input",
        case.layout,
        case.operation.domain(),
        None,
    )
    .await?;
    let recipe = unary::prepare(input.tensor.layout())?;
    let work = recipe.work::<T>()?;
    let metadata = metadata(recipe.metadata(), device).await?;
    let mut output = TensorMut::full(T::default(), &case.shape()?, device).await?;
    let select = |args: &unary::UnaryArgs<T, O::Parameter>| -> Result<unary::Kernel<T, O::Parameter>> {
        let backend = match device {
            #[cfg(feature = "hip")]
            Device::Hip(_) => clumsy_compute::launch::Backend::Hip,
            _ => clumsy_compute::launch::Backend::Cuda,
        };
        let entry = args.kernel_for(backend, &op, &work)?;
        // Retain the explicit strided-on-dense scalar control.
        Ok(if case.role == Role::Strided && entry.name() == O::CONTIGUOUS.name() {
            O::STRIDED
        } else {
            entry
        })
    };
    // Fixtures use aligned native allocations. Predict selection from the
    // logical origin, then verify it against the bound addresses before launch.
    let selection = recipe.bind(
        std::ptr::without_provenance::<T>(input.tensor.start_offset() * std::mem::size_of::<T>()),
        std::ptr::null_mut(),
        op.parameter(),
    );
    let entry = select(&selection)?;
    let kernel = Kernel::new(device, &clumsy_kernels::UNARY, &entry);
    let mut inputs = vec![&input.tensor];
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&inputs, &mut outputs, &[], &work, |inputs, outputs, _| {
                let mut args = recipe.bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?, op.parameter());
                if metadata.is_some() {
                    args = args.with_metadata(inputs[1].dense::<u8>()?);
                }
                ensure!(
                    select(&args)?.name() == entry.name(),
                    "bound unary selection differs from fixture alignment"
                );
                Ok(args)
            })
            .await?
    };
    let mut result = protocol
        .execute(
            &mut prepared,
            device,
            mode,
            case.elements as u64 * 2 * case.dtype.bytes() as u64,
        )
        .await?;
    result["entrypoint"] = json!(entry.name());
    drop(prepared);
    finish(case, device, mode, assets, &[input], output.as_tensor(), result).await
}
async fn binary<T: Element, U: TensorElement + Default, O: BinaryKernel<T, Output = U>>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
    op: O,
) -> Result<Value> {
    let rng = Rng::new(case.seed);
    let lhs = input::<T>(
        case,
        device,
        &rng,
        "lhs",
        Layout::Contiguous,
        (-1., 1.),
        case.operation.comparison().then_some(7),
    )
    .await?;
    let range = if case.operation == Operation::Div {
        (0.25, 2.)
    } else {
        (-1., 1.)
    };
    let rhs = input::<T>(
        case,
        device,
        &rng,
        "rhs",
        case.layout,
        range,
        case.operation.comparison().then_some(5),
    )
    .await?;
    let recipe = binary::prepare(lhs.tensor.layout(), rhs.tensor.layout())?;
    let work = recipe.work::<T>()?;
    let metadata = metadata(recipe.metadata(), device).await?;
    let mut output = TensorMut::full(U::default(), &case.shape()?, device).await?;
    let entry = O::KERNELS[match case.role {
        Role::Contiguous => binary::BinaryEntry::Contiguous,
        Role::Strided => binary::BinaryEntry::Strided,
    } as usize];
    let kernel = Kernel::new(device, &clumsy_kernels::BINARY, &entry);
    let mut inputs = vec![&lhs.tensor, &rhs.tensor];
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&inputs, &mut outputs, &[], &work, |inputs, outputs, _| {
                let mut args = recipe
                    .bind(
                        inputs[0].dense::<T>()?,
                        inputs[1].dense::<T>()?,
                        outputs[0].dense::<U>()?,
                    )
                    .with_parameter(op);
                if metadata.is_some() {
                    args = args.with_metadata(inputs[2].dense::<u8>()?);
                }
                Ok(args)
            })
            .await?
    };
    let result = protocol
        .execute(
            &mut prepared,
            device,
            mode,
            case.elements as u64 * (2 * case.dtype.bytes() + std::mem::size_of::<U>()) as u64,
        )
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &[lhs, rhs], output.as_tensor(), result).await
}
/// The public FMA/where packet contract: dimensions followed by three strides.
/// Tensor logical origins are applied by dense(), not duplicated in metadata.
fn ternary_axes(case: &Case, inputs: &[Input; 3]) -> Result<Vec<u64>> {
    if case.layout == Layout::Contiguous {
        return Ok(Vec::new());
    }
    let shape = case.shape()?;
    let mut axes = shape.iter().map(|&n| n as u64).collect::<Vec<_>>();
    for input in inputs {
        axes.extend(input.tensor.layout().strides().map(|s| s as u64));
    }
    Ok(axes)
}
async fn fma<T: Element + FmaKernel>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    let rng = Rng::new(case.seed);
    let saved = [
        input::<T>(case, device, &rng, "input", Layout::Contiguous, (-1., 1.), None).await?,
        input::<T>(case, device, &rng, "multiplier", case.layout, (-1., 1.), None).await?,
        input::<T>(case, device, &rng, "addend", Layout::Contiguous, (-1., 1.), None).await?,
    ];
    let axes = ternary_axes(case, &saved)?;
    let rank = case.shape()?.len();
    let inline = clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&axes, rank, case.elements);
    let metadata = if axes.is_empty() || inline.is_some() {
        None
    } else {
        Some(Tensor::from_slice_on(&axes, &[axes.len()], device).await?)
    };
    let mut output = TensorMut::full(T::default(), &case.shape()?, device).await?;
    let entry = T::KERNEL;
    let kernel = Kernel::new(device, &clumsy_kernels::TERNARY, &entry);
    let mut inputs = saved.iter().map(|v| &v.tensor).collect::<Vec<_>>();
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
                let args = FmaArgs::new(
                    inputs[0].dense::<T>()?,
                    inputs[1].dense::<T>()?,
                    inputs[2].dense::<T>()?,
                    outputs[0].dense::<T>()?,
                    case.elements,
                    Fma::default(),
                );
                Ok(if let Some(inline) = inline {
                    args.with_inline(inline)
                } else if metadata.is_some() {
                    args.with_strides(inputs[3].dense::<u64>()?, rank)
                } else {
                    args
                })
            })
            .await?
    };
    let result = protocol
        .execute(
            &mut prepared,
            device,
            mode,
            case.elements as u64 * 4 * case.dtype.bytes() as u64,
        )
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &saved, output.as_tensor(), result).await
}
trait Mask: TensorElement {
    fn sample(i: usize) -> Self;
}
macro_rules! masks {($($ty:ty),+)=>{$(impl Mask for $ty {fn sample(i:usize)->Self {(i%3) as Self}})+};}
masks!(u8, u16, u32);
impl Mask for i64 {
    fn sample(i: usize) -> Self {
        [-1, 0, 1, 2][i % 4]
    }
}
async fn selection<T: Element, I: Mask + WhereKernel<T>>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Assets<'_>,
) -> Result<Value> {
    let rng = Rng::new(case.seed);
    let shape = case.shape()?;
    let mask = (0..case.elements).map(I::sample).collect::<Vec<_>>();
    let saved = [
        Input {
            name: "condition",
            tensor: Tensor::from_slice_on(&mask, &shape, device).await?,
            backing: case.elements,
        },
        input::<T>(case, device, &rng, "on_true", case.layout, (-1., 1.), None).await?,
        input::<T>(case, device, &rng, "on_false", Layout::Contiguous, (-1., 1.), None).await?,
    ];
    let axes = ternary_axes(case, &saved)?;
    let inline = clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&axes, shape.len(), case.elements);
    let metadata = if axes.is_empty() || inline.is_some() {
        None
    } else {
        Some(Tensor::from_slice_on(&axes, &[axes.len()], device).await?)
    };
    let mut output = TensorMut::full(T::default(), &shape, device).await?;
    let entry = I::KERNEL;
    let kernel = Kernel::new(device, &clumsy_kernels::TERNARY, &entry);
    let mut inputs = saved.iter().map(|v| &v.tensor).collect::<Vec<_>>();
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
                let mut args = WhereArgs::new(
                    inputs[0].dense::<I>()?,
                    inputs[1].dense::<T>()?,
                    inputs[2].dense::<T>()?,
                    outputs[0].dense::<T>()?,
                    case.elements,
                );
                if let Some(inline) = inline {
                    args = args.with_inline(inline);
                } else if metadata.is_some() {
                    args = args.with_strides(inputs[3].dense::<u64>()?, shape.len());
                }
                Ok(args)
            })
            .await?
    };
    let result = protocol
        .execute(
            &mut prepared,
            device,
            mode,
            case.elements as u64 * (3 * case.dtype.bytes() + std::mem::size_of::<I>()) as u64,
        )
        .await?;
    drop(prepared);
    finish(case, device, mode, assets, &saved, output.as_tensor(), result).await
}
fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::U8 => "u8",
        DType::U16 => "u16",
        DType::U32 => "u32",
        DType::I64 => "i64",
        _ => unreachable!("forward fixture dtype"),
    }
}
fn bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    fn raw<T: Copy>(values: &[T]) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }.to_vec()
    }
    Ok(match tensor.dtype() {
        DType::F32 => raw(&tensor.as_slice::<f32>()?),
        DType::F64 => raw(&tensor.as_slice::<f64>()?),
        DType::U8 => raw(&tensor.as_slice::<u8>()?),
        DType::U16 => raw(&tensor.as_slice::<u16>()?),
        DType::U32 => raw(&tensor.as_slice::<u32>()?),
        DType::I64 => raw(&tensor.as_slice::<i64>()?),
        _ => unreachable!("forward fixture dtype"),
    })
}
async fn finish(
    case: &Case,
    device: &Device,
    mode: Mode,
    assets: Assets<'_>,
    inputs: &[Input],
    output: &Tensor,
    mut result: Value,
) -> Result<Value> {
    result["inputs"]=json!(inputs.iter().map(|v|json!({"shape":v.tensor.layout().dims().collect::<Vec<_>>(),
        "strides":v.tensor.layout().strides().collect::<Vec<_>>(),"offset":v.tensor.start_offset(),"dtype":dtype_name(v.tensor.dtype())})).collect::<Vec<_>>());
    result["output_shape"] = json!(output.layout().dims().collect::<Vec<_>>());
    result["output_dtype"] = json!(dtype_name(output.dtype()));
    result["numerical_contract"] = json!(case.operation.contract());
    result["parameters"] = case.parameters();
    if case.operation.extreme().is_some_and(|(_, index)| index) {
        result["parameters"]["strict"] = json!(clumsy_compute::math::STRICT_MATH);
    }
    if let Some(tolerance) = case.operation.tolerance(case.dtype) {
        result["tolerance"] = json!(tolerance);
    }
    result["input_recipe"] = if case.operation == Operation::Fill {
        json!({"generator":"none"})
    } else {
        json!({"generator":if case.operation.comparison(){"comparison-grid-v1"}else{"tensor-rng-uniform-v1"},
        "seed":case.seed,"domain":case.operation.domain(),"division_rhs_domain":[0.25,2.0],
        "mask_pattern":if case.operation==Operation::WhereI64{vec![-1,0,1,2]}else{vec![0,1,2]},
        "backing_elements":inputs.iter().map(|v|v.backing).collect::<Vec<_>>()})
    };
    if let Some(op) = case.operation.index_op() {
        result["input_recipe"]["indices"] = if op.updates() {
            json!({"generator":"axis-rotation-v1","dtype":"i64","layout":"contiguous","formula":"(axis_coordinate + seed%bound)%bound",
                "unique_destinations":true,"source_axis_extent":case.index_source_shape()?[case.axis.unwrap()]})
        } else {
            json!({"generator":"paired-modulo-v1","dtype":"i64","layout":"contiguous","formula":"(floor(i/2)*17 + seed%bound)%bound"})
        };
        result["index_validation"] =
            json!("valid by construction; separate Tensor validation/readback excluded from kernel timing");
    }
    if case.operation == Operation::CrossEntropy {
        result["input_recipe"]["labels"] = json!({"generator":"class-modulo-v1","dtype":"i64","layout":"contiguous","formula":"(row*17 + seed%classes)%classes"});
        result["label_validation"] =
            json!("valid by construction; separate Tensor validation/readback excluded from kernel timing");
    }
    if case.operation.is_sort() {
        result["sort_contract"] =
            json!("stable ascending finite values; exceptional bit-total ordering qualified separately");
        result["native_output_difference"] = json!(if case.operation == Operation::Argsort {
            "Clumsy U32 indices; ATen I64 indices with internal sorted values"
        } else {
            "Clumsy values only; ATen sort also produces I64 indices"
        });
    }
    if mode == Mode::Correctness {
        device.synchronize().await?;
        let output = output.to_device(&Device::Cpu).await?;
        let nonfinite = match output.dtype() {
            DType::F32 => output.as_slice::<f32>()?.iter().filter(|v| !v.is_finite()).count(),
            DType::F64 => output.as_slice::<f64>()?.iter().filter(|v| !v.is_finite()).count(),
            DType::U8 | DType::U32 => 0,
            _ => unreachable!(),
        };
        result["status"] = json!(if nonfinite == 0 { "passed" } else { "failed" });
        let data = bytes(&output)?;
        result["correctness"] = json!({"reference":"none; requires separately collected native LibTorch reference",
            "not_pytorch_parity":true,"criterion":"finite output only; no local mathematical reference",
            "checked":output.numel(),"nonfinite":nonfinite,"output_sha256":hash_bytes(&data)});
        if let Some(root) = assets {
            ensure!(
                cfg!(target_endian = "little"),
                "raw-le-v1 assets require a little-endian host"
            );
            result["assets"] = json!({"format":"raw-le-v1","output":asset(root,&data)?});
        }
        for input in inputs {
            let backing = input
                .tensor
                .to_device(&Device::Cpu)
                .await?
                .view(DynLayout::contiguous(&[input.backing])?, 0)?;
            let data = bytes(&backing)?;
            result["correctness"][format!("{}_backing_sha256", input.name)] = json!(hash_bytes(&data));
            if let Some(root) = assets {
                result["assets"][input.name] = asset(root, &data)?;
            }
        }
    }
    Ok(result)
}
