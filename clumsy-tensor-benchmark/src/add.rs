//! The first recipe. No loader, raw driver, copied ABI or copied launch geometry.
use crate::execution::Protocol;
use crate::records::hash_bytes;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    VectorElement,
    ops::Add,
};
use clumsy_kernels::binary;
use clumsy_kernels::binary::arguments::BinaryEntry;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_tensor::{
    Device,
    DynLayout,
    Rng,
    Tensor,
    TensorElement,
    TensorMut,
    operation::kernel::Kernel,
};
use clumsy_tensor_benchmark::{
    ADD_MODULE,
    Case,
    Dtype,
    Layout,
    Mode,
    Role,
};
use serde_json::{
    Value,
    json,
};

pub async fn run(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Option<&std::path::Path>,
) -> Result<Value> {
    match case.dtype {
        Dtype::F32 => typed::<f32>(case, device, mode, protocol, assets).await,
        Dtype::F64 => typed::<f64>(case, device, mode, protocol, assets).await,
    }
}

trait Element: TensorElement + VectorElement<16> + Default + std::ops::Add<Output = Self> {
    fn bits(self) -> u64;
    fn value(self) -> f64;
}
impl Element for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
    fn value(self) -> f64 {
        self as f64
    }
}
impl Element for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn value(self) -> f64 {
        self
    }
}

async fn typed<T: Element>(
    case: &Case,
    device: &Device,
    mode: Mode,
    protocol: &Protocol,
    assets: Option<&std::path::Path>,
) -> Result<Value>
where
    Add: BinaryKernel<T, Output = T>,
{
    let shape = case.shape()?;
    let rng = Rng::new(case.seed);
    let lhs = rng
        .uniform(&shape, case.dtype.tensor(), device, -1., 1.)
        .await?
        .into_tensor();
    let rhs = match case.layout {
        Layout::Contiguous => rng
            .uniform(&shape, case.dtype.tensor(), device, -1., 1.)
            .await?
            .into_tensor(),
        Layout::Transpose => rng
            .uniform(&[shape[1], shape[0]], case.dtype.tensor(), device, -1., 1.)
            .await?
            .into_tensor()
            .permute(&[1, 0])?,
        Layout::Stride2 => rng
            .uniform(&[case.elements * 2], case.dtype.tensor(), device, -1., 1.)
            .await?
            .into_tensor()
            .view(DynLayout::strided(&[case.elements], &[2])?, 1)?,
        Layout::RowBroadcast => rng
            .uniform(&[shape[1]], case.dtype.tensor(), device, -1., 1.)
            .await?
            .into_tensor(),
    };
    let recipe = binary::prepare(lhs.layout(), rhs.layout())?;
    let work = recipe.work::<T>()?;
    let metadata = if recipe.metadata().is_empty() {
        None
    } else {
        Some(Tensor::from_slice_on(recipe.metadata(), &[recipe.metadata().len()], device).await?)
    };
    let mut output = TensorMut::full(T::default(), &shape, device).await?;
    let index = match case.role {
        Role::Contiguous => BinaryEntry::Contiguous,
        Role::Strided => BinaryEntry::Strided,
    } as usize;
    let entry = <Add as BinaryKernel<T>>::KERNELS[index];
    let module = clumsy_kernels::MODULES
        .iter()
        .find(|module| module.name() == ADD_MODULE)
        .context("arity device module is disabled")?;
    let kernel = Kernel::new(device, module, &entry);
    let mut inputs = vec![&lhs, &rhs];
    if let Some(metadata) = &metadata {
        inputs.push(metadata);
    }
    let mut outputs;
    // The production preparation owns broadcasting and the ABI. Every pointee
    // is a retained Tensor; the disjoint output is fully overwritten on each run.
    let mut prepared = {
        outputs = [&mut output];
        unsafe {
            kernel
                .prepare_into(&inputs, &mut outputs, &[], &work, |inputs, outputs, _| {
                    let mut args = recipe.bind(
                        inputs[0].dense::<T>()?,
                        inputs[1].dense::<T>()?,
                        outputs[0].dense::<T>()?,
                    );
                    if metadata.is_some() {
                        args = args.with_metadata(inputs[2].dense::<u8>()?);
                    }
                    Ok(args.with_parameter(Add))
                })
                .await?
        }
    };
    let tensor_layout = |tensor: &Tensor| {
        json!({"shape":tensor.layout().dims().collect::<Vec<_>>(),
        "strides":tensor.layout().strides().collect::<Vec<_>>(),"offset":tensor.start_offset()})
    };
    let mut result = json!({"inputs":[tensor_layout(&lhs),tensor_layout(&rhs)],
        "output_shape":shape,"numerical_contract":"native_add",
        "input_recipe":{"generator":"tensor-rng-uniform-v1","seed":case.seed,"streams":[0,1],
            "min":-1.0,"max":1.0,"dtype":case.dtype,"rhs_backing_elements":case.rhs_backing_elements()?}});
    result.as_object_mut().unwrap().extend(
        protocol
            .execute(
                &mut prepared,
                device,
                mode,
                case.elements as u64 * 3 * case.dtype.bytes() as u64,
            )
            .await?
            .as_object()
            .unwrap()
            .clone(),
    );
    drop(prepared);
    if mode == Mode::Correctness {
        device.synchronize().await?;
        let lhs = lhs.to_device(&Device::Cpu).await?;
        let rhs = rhs.to_device(&Device::Cpu).await?;
        let output = output.as_tensor().to_device(&Device::Cpu).await?;
        let lhs = lhs.as_slice::<T>()?;
        // Copy preserves backing/layout. View the initialized backing, then use
        // an independent scalar address calculation rather than the kernel mapper.
        let rhs = rhs.view(DynLayout::contiguous(&[case.rhs_backing_elements()?])?, 0)?;
        let rhs = rhs.as_slice::<T>()?;
        let output = output.as_slice::<T>()?;
        let mut mismatches = 0usize;
        let mut max_abs = 0f64;
        let mut first = None;
        for (i, &actual) in output.iter().enumerate() {
            let j = match case.layout {
                Layout::Contiguous => i,
                Layout::Stride2 => i * 2 + 1,
                Layout::Transpose => (i % shape[1]) * shape[0] + i / shape[1],
                Layout::RowBroadcast => i % shape[1],
            };
            let expected = lhs[i] + rhs[j];
            if expected.bits() != actual.bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some(json!({"index":i,"expected_bits":expected.bits(),"actual_bits":actual.bits()}));
                }
            }
            max_abs = max_abs.max((expected.value() - actual.value()).abs());
        }
        fn bytes<T: Element>(values: &[T]) -> &[u8] {
            // Element is implemented only for initialized f32/f64 in this module.
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
        }
        result["status"] = json!(if mismatches == 0 { "passed" } else { "failed" });
        result["correctness"] = json!({"reference":"local_host_scalar_add","not_pytorch_parity":true,
            "criterion":"all output bits equal host addition in the input dtype","checked":output.len(),
            "mismatches":mismatches,"max_abs":max_abs,"first_mismatch":first,
            "lhs_backing_sha256":hash_bytes(bytes(&lhs)),"rhs_backing_sha256":hash_bytes(bytes(&rhs)),
            "output_sha256":hash_bytes(bytes(&output))});
        if let Some(root) = assets {
            ensure!(
                cfg!(target_endian = "little"),
                "raw-le-v1 assets require a little-endian host"
            );
            result["assets"] = json!({"format":"raw-le-v1","lhs":crate::records::asset(root,bytes(&lhs))?,
                "rhs":crate::records::asset(root,bytes(&rhs))?,"output":crate::records::asset(root,bytes(&output))?});
        }
    }
    Ok(result)
}
