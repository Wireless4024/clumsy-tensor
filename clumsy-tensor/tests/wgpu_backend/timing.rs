//! Compare identical resident bindings, not Tensor allocation or upload latency.
use super::*;
use clumsy_compute::memory::Global;
use clumsy_kernels::{
    nn::{
        PreparedMatmul,
        gemm::clumsy_gemm_shader_bf16,
        paged::portable::{
            StreamArgs,
            clumsy_attention_stream_bf16,
        },
    },
    reduce::{
        arguments::RmsNormArgs,
        exports::clumsy_rmsnorm_bf16_workgroup,
    },
};
use std::time::Instant;

/// # Safety
/// `bind` must describe a complete overwrite of the dense BF16 destination on each run.
async unsafe fn measure<A: Copy>(
    owner: &Device,
    entry: TypedKernel<A>,
    module: &Module,
    inputs: &[&Tensor],
    expected: &Tensor,
    bind: impl Fn(&[Input<'_>], &[Output<'_>]) -> Result<A>,
) -> Result<()> {
    let Device::Dynamic(dynamic) = owner else {
        unreachable!()
    };
    let features = clumsy_wgpu_backend::device_features(dynamic.erased()).unwrap();
    let dims = expected.layout().dims().collect::<Vec<_>>();
    let kernel = Kernel::new(owner, module, &entry);
    let mut output = TensorMut::from_slice_on(&vec![BF16::ZERO; expected.numel()], &dims, owner).await?;
    let reference = to_le_bytes(expected).await?;
    for cold in [true, false] {
        let mut outputs = [&mut output];
        let start = Instant::now();
        // SAFETY: all inputs stay read leased and the fresh disjoint output is exclusively held.
        let mut prepared = unsafe {
            kernel
                .prepare_into(inputs, &mut outputs, &[], &(), |i, o, _| bind(i, o))
                .await?
        };
        eprintln!("{} cold={cold} prepare={:?}", entry.name(), start.elapsed());
        if cold {
            prepared.run()?;
        } else if !features.contains(clumsy_wgpu_backend::TIMESTAMP_QUERY) {
            let error = prepared.time(1).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<TensorError>(),
                Some(TensorError::UnsupportedBackend { .. })
            ));
            eprintln!("{} GPU timing unavailable: {error}", entry.name());
        } else {
            const N: usize = 16;
            assert!(prepared.time(0).is_err());
            for _ in 0..3 {
                prepared.run()?;
            }
            owner.synchronize().await?;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..N {
                    prepared.run()?;
                }
                let submitted = Instant::now();
                owner.synchronize().await?;
                let completion = submitted.elapsed();
                let sample = prepared.time(N)?;
                assert_eq!(sample.method, "wgpu_pass_timestamps");
                assert_eq!(sample.repetitions, N);
                assert!(sample.mean_us().is_finite() && sample.mean_us() > 0.);
                eprintln!(
                    "{} n={N} host_submit_us={:.3} host_drain_us={:.3} gpu_mean_us={:.3}",
                    entry.name(),
                    (submitted - start).as_secs_f64() * 1e6,
                    completion.as_secs_f64() * 1e6,
                    sample.mean_us()
                );
            }
        }
        drop(prepared);
        assert!(
            to_le_bytes(&output).await? == reference,
            "{} differs from CPU",
            entry.name()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a reserved WGPU adapter and NN/Reduce archives"]
async fn prepared_bf16_device_timing() -> Result<()> {
    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    log_shaders(&owner, &["nn", "reduce"]);
    let nn = clumsy_wgpu_backend::nn_module();
    let reduce = clumsy_wgpu_backend::reduce_module();
    for module in [&nn, &reduce] {
        for cold in [true, false] {
            let start = Instant::now();
            let _loaded = dynamic.load_module(module).await?;
            eprintln!("{} cold={cold} module={:?}", module.name(), start.elapsed());
        }
    }

    let dense = |dims: &[usize], seed: usize| {
        let values = (0..dims.iter().product::<usize>())
            .map(|i| BF16::from_f32((((i + seed) * 7 % 17) as f32 - 8.) / 8.))
            .collect::<Vec<_>>();
        Tensor::from_slice(&values, dims)
    };
    let x = dense(&[128, 256], 1)?;
    let w = dense(&[256, 128], 2)?;
    let scale = dense(&[256], 3)?;
    let input = x.to_device(&owner).await?;
    let product = x.matmul(&w, None).await?;
    let plan = PreparedMatmul::new(x.layout(), w.layout())?;
    // SAFETY: contiguous compatible matrices with the plan's full output shape.
    unsafe {
        measure(
            &owner,
            clumsy_gemm_shader_bf16::TYPED,
            &nn,
            &[&input, &w.to_device(&owner).await?],
            &product,
            |i, o| {
                let lhs = i[0].dense::<BF16>()?;
                let mut args = plan.gemm(lhs, i[1].dense()?, o[0].dense()?)?;
                // No batch axes; bind a live read-only resource.
                args.axes = Global::new(lhs.cast());
                Ok(args)
            },
        )
        .await?;
    }
    let normalized = clumsy_tensor::operation::normalization::rms_norm(&x, &scale, 1e-6).await?;
    // SAFETY: 128 contiguous rows of 256 values and one scale per column.
    unsafe {
        measure(
            &owner,
            clumsy_rmsnorm_bf16_workgroup::TYPED,
            &reduce,
            &[&input, &scale.to_device(&owner).await?],
            &normalized,
            |i, o| {
                Ok(RmsNormArgs {
                    source: Global::new(i[0].dense()?),
                    weight: Global::new(i[1].dense()?),
                    output: Global::new_mut(o[0].dense()?),
                    rows: 128,
                    cols: 256,
                    eps: 1e-6,
                })
            },
        )
        .await?;
    }

    let q = dense(&[64, 4, 64], 4)?;
    let k = dense(&[64, 4, 64], 5)?;
    let v = dense(&[64, 4, 64], 6)?;
    let attended = clumsy_tensor::paged::sdpa(&q, &k, &v, 0, 0.125, None).await?;
    let queries: Vec<u32> = (0..64).flat_map(|pos| [0, pos]).collect();
    let inputs = [
        q.to_device(&owner).await?,
        k.to_device(&owner).await?,
        v.to_device(&owner).await?,
        Tensor::from_slice_on(&[0u32], &[1], &owner).await?,
        Tensor::from_slice_on(&queries, &[64, 2], &owner).await?,
    ];
    // SAFETY: each query sees the dense prefix ending at its own position; no page lookup.
    unsafe {
        measure(
            &owner,
            clumsy_attention_stream_bf16::TYPED,
            &nn,
            &inputs.each_ref(),
            &attended,
            |i, o| {
                Ok(StreamArgs {
                    query: Global::new(i[0].dense()?),
                    key: Global::new(i[1].dense()?),
                    value: Global::new(i[2].dense()?),
                    tables: Global::new(i[3].dense()?),
                    queries: Global::new(i[4].dense()?),
                    output: Global::new_mut(o[0].dense()?),
                    strides: [[256, 64, 1]; 3],
                    tokens: 64,
                    heads: 4,
                    kv_heads: 4,
                    dim: 64,
                    block_size: 0,
                    max_len: 64,
                    window: 0,
                    causal: 1,
                    ascending: 0,
                    columns: 64,
                    scale: 0.125,
                })
            },
        )
        .await?;
    }
    Ok(())
}
