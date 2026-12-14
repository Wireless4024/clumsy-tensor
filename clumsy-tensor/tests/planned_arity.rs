#![cfg(feature = "cuda")]
use clumsy_compute::Cast;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F16,
    Tensor,
};

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn tensor_dispatch_matches_cpu_for_inline_six_and_external_scalar_layouts() {
    let device = Device::cuda(0).unwrap();
    let mut comparisons = 0usize;
    for rank in [2, 4, 5, 6, 7, 9] {
        for broadcast in [false, true] {
            let dims: Vec<usize> = (0..rank).map(|i| 2 + i % 2).collect();
            let mut sa = vec![0; rank];
            let mut sb = vec![0; rank];
            let mut na = 1;
            let mut nb = 1;
            for i in (0..rank).rev() {
                sa[i] = na + 2 + i % 3;
                sb[i] = if broadcast && i % 2 == 0 {
                    0
                } else {
                    nb + 3 + 2 * (i % 2)
                };
                na += (dims[i] - 1) * sa[i];
                nb += (dims[i] - 1) * sb[i];
            }
            let prepared = clumsy_kernels::binary::prepare(
                &DynLayout::strided(&dims, &sa).unwrap(),
                &DynLayout::strided(&dims, &sb).unwrap(),
            )
            .unwrap();
            let args = prepared.bind(
                core::ptr::null::<f32>(),
                core::ptr::null::<f32>(),
                core::ptr::null_mut::<f32>(),
            );
            assert_eq!(args.rank(), rank);
            assert_eq!(args.is_indirect(), rank > 6);
            macro_rules! dtype {
                ($ty:ty) => {{
                    let a: Vec<$ty> = (0..na + 2).map(|i| ((i % 23 + 1) as f64 * 0.25).conv()).collect();
                    let b: Vec<$ty> = (0..nb + 3).map(|i| ((i % 17 + 1) as f64 * 0.25).conv()).collect();
                    let al = DynLayout::strided(&dims, &sa).unwrap();
                    let bl = DynLayout::strided(&dims, &sb).unwrap();
                    let host_a = Tensor::from_slice(&a, &[a.len()])
                        .unwrap()
                        .view(al.clone(), 1)
                        .unwrap();
                    let host_b = Tensor::from_slice(&b, &[b.len()])
                        .unwrap()
                        .view(bl.clone(), 2)
                        .unwrap();
                    let gpu_a = Tensor::from_slice_on(&a, &[a.len()], &device)
                        .await
                        .unwrap()
                        .view(al, 1)
                        .unwrap();
                    let gpu_b = Tensor::from_slice_on(&b, &[b.len()], &device)
                        .await
                        .unwrap()
                        .view(bl, 2)
                        .unwrap();
                    macro_rules! operation {
                        ($op:ident) => {{
                            let expected = host_a.$op(&host_b).await.unwrap();
                            let result = gpu_a
                                .$op(&gpu_b)
                                .await
                                .unwrap()
                                .to_device(&Device::Cpu)
                                .await
                                .unwrap();
                            let expected = expected.as_slice::<$ty>().unwrap();
                            let result = result.as_slice::<$ty>().unwrap();
                            for (a, b) in result.iter().zip(expected.iter()) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "rank={rank} broadcast={broadcast} {} {}",
                                    stringify!($ty),
                                    stringify!($op)
                                );
                            }
                            comparisons += result.len();
                        }};
                    }
                    operation!(add);
                    operation!(sub);
                    operation!(mul);
                    operation!(div);
                }};
            }
            dtype!(f32);
            dtype!(f64);
            dtype!(F16);
            dtype!(BF16);
        }
    }
    assert!(comparisons > 100_000);
    println!("PLANNED_BINARY_PASS comparisons={comparisons}");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn planned_packet_paths_preserve_pitches_broadcasts_rotated_tails_and_offsets() {
    let device = Device::cuda(0).unwrap();
    let mut comparisons = 0usize;
    // These qualify packets as well as scalar fallbacks. In particular, a
    // single-row tail and a rotating multi-row output alignment are different.
    for rows in [1usize, 3] {
        for columns in [0usize, 1, 3, 4, 7, 8, 9, 16, 17, 33, 257] {
            for broadcast in [false, true] {
                for shifted in [false, true] {
                    let pitch = columns.div_ceil(8) * 8 + 8;
                    let dims = [rows, columns];
                    let sa = [pitch, 1];
                    let sb = [if broadcast { 0 } else { pitch + 8 }, 1];
                    let ao = usize::from(shifted);
                    let bo = 2 * usize::from(shifted);
                    let na = ao + rows * pitch + 8;
                    let nb = bo + rows * (pitch + 8) + 8;
                    macro_rules! dtype { ($ty:ty) => {{
                let a:Vec<$ty>=(0..na).map(|i|((i%23+1) as f64*0.25).conv()).collect();
                let b:Vec<$ty>=(0..nb).map(|i|((i%17+1) as f64*0.25).conv()).collect();
                let al=DynLayout::strided(&dims,&sa).unwrap();let bl=DynLayout::strided(&dims,&sb).unwrap();
                let host_a=Tensor::from_slice(&a,&[na]).unwrap().view(al.clone(),ao).unwrap();
                let host_b=Tensor::from_slice(&b,&[nb]).unwrap().view(bl.clone(),bo).unwrap();
                let gpu_a=Tensor::from_slice_on(&a,&[na],&device).await.unwrap().view(al,ao).unwrap();
                let gpu_b=Tensor::from_slice_on(&b,&[nb],&device).await.unwrap().view(bl,bo).unwrap();
                macro_rules! operation { ($op:ident) => {{
                    let expected=host_a.$op(&host_b).await.unwrap();
                    let result=gpu_a.$op(&gpu_b).await.unwrap().to_device(&Device::Cpu).await.unwrap();
                    let expected=expected.as_slice::<$ty>().unwrap();let result=result.as_slice::<$ty>().unwrap();
                    assert_eq!(expected.len(),result.len());
                    for (a,b) in result.iter().zip(expected.iter()) {
                        assert_eq!(a.to_bits(),b.to_bits(),"rows={rows} columns={columns} broadcast={broadcast} shifted={shifted} {} {}",stringify!($ty),stringify!($op));
                    }
                    comparisons+=result.len();
                }}; }
                operation!(add);operation!(sub);operation!(mul);operation!(div);
            }}; }
                    dtype!(f32);
                    dtype!(f64);
                    dtype!(F16);
                    dtype!(BF16);
                }
            }
        }
    }
    assert!(comparisons > 90_000);
    println!("PLANNED_PACKET_PASS comparisons={comparisons}");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn gpu_aware_narrow_division_matches_existing_scalar_semantics_across_selection_boundary() {
    let device = Device::cuda(0).unwrap();
    for len in [17usize, 4096, 65536, 131072] {
        macro_rules! dtype {
            ($ty:ty) => {{
                let a: Vec<$ty> = (0..len).map(|i| ((i % 31 + 1) as f64 * 0.125).conv()).collect();
                let b: Vec<$ty> = (0..len).map(|i| ((i % 17 + 1) as f64 * 0.25).conv()).collect();
                let result = Tensor::from_slice_on(&a, &[len], &device)
                    .await
                    .unwrap()
                    .div(&Tensor::from_slice_on(&b, &[len], &device).await.unwrap())
                    .await
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .await
                    .unwrap();
                for (index, value) in result.as_slice::<$ty>().unwrap().iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        (a[index] / b[index]).to_bits(),
                        "len={len} index={index} {}",
                        stringify!($ty)
                    );
                }
            }};
        }
        dtype!(F16);
        dtype!(BF16);
    }
}
