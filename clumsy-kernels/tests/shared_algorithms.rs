#![cfg(any(feature = "cuda", feature = "hip"))]
//! Supplied native images must execute the same algorithms as the host entries.
use clumsy_kernels::{
    DATA,
    Image,
    data::row_sort::{
        RowSortArgs,
        RowSortKernel,
        Sort,
        SortOrder,
        SortStability,
    },
};

fn bits(count: usize) -> Vec<u64> {
    let mut state = 17u64;
    (0..count)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match i % 13 {
                0 => 0,
                1 => 1 << 63,
                2 => u64::MAX,
                3 => 0x7ff8000000001234,
                4 => 0x7ff0000000000001,
                _ => state,
            }
        })
        .collect()
}
macro_rules! native_sort {
    ($test:ident,$backend:ident,$context:ident) => {
        #[test]
        #[ignore = "requires the named native device and CLUMSY_TEST_KERNEL_IMAGES"]
        fn $test() {
            use clumsy_kernels::{
                Modules,
                $backend::$context,
            };
            let directory =
                std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("supply current native images explicitly");
            let context = $context::new(0).unwrap();
            let stream = context.new_stream().unwrap();
            let mut modules = Modules::with_images(
                context,
                Image::from_directory(std::path::Path::new(&directory)).unwrap(),
            )
            .unwrap();
            macro_rules! check {
                ($ty:ty,$convert:expr) => {{
                    for cols in [
                        2usize, 17, 33, 127, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097,
                    ] {
                        let input = bits(3 * cols).into_iter().map($convert).collect::<Vec<$ty>>();
                        let source = stream.clone_htod(&input).unwrap();
                        let (source_address, source_guard) = source.device_ptr(&stream).unwrap();
                        let sentinel = ($convert)(0x1234567812345678);
                        for order in [SortOrder::Asc, SortOrder::Desc] {
                            for stability in [SortStability::Stable, SortStability::Unstable] {
                                let options = Sort { order, stability };
                                let mut expected_indices = vec![77u32; input.len() + 2];
                                let mut expected_keys = vec![sentinel; input.len() + 2];
                                unsafe {
                                    <$ty>::ARGSORT.dispatch(RowSortArgs::new(
                                        input.as_ptr(),
                                        expected_indices.as_mut_ptr().add(1),
                                        3,
                                        cols,
                                        options,
                                    ));
                                    <$ty>::KEYS.dispatch(RowSortArgs::new(
                                        input.as_ptr(),
                                        expected_keys.as_mut_ptr().add(1),
                                        3,
                                        cols,
                                        options,
                                    ));
                                }
                                let mut indices = stream.clone_htod(&vec![77u32; input.len() + 2]).unwrap();
                                let mut keys = stream.clone_htod(&vec![sentinel; input.len() + 2]).unwrap();
                                let (indices_address, indices_guard) = indices.device_ptr_mut(&stream).unwrap();
                                let (keys_address, keys_guard) = keys.device_ptr_mut(&stream).unwrap();
                                let index_args = RowSortArgs::new(
                                    source_address as *const $ty,
                                    (indices_address + 4) as *mut u32,
                                    3,
                                    cols,
                                    options,
                                );
                                let key_args = RowSortArgs::new(
                                    source_address as *const $ty,
                                    (keys_address + size_of::<$ty>() as u64) as *mut $ty,
                                    3,
                                    cols,
                                    options,
                                );
                                let decision = modules.plan(&DATA, &<$ty>::ARGSORT, &index_args, &()).unwrap();
                                if cols <= 4096 {
                                    let clumsy_kernels::launch::LaunchDecision::Run(plan) = decision else {
                                        panic!("nonempty shared sort")
                                    };
                                    // Three rows fit in one, two or three tiles depending on padded width.
                                    let groups = match cols {
                                        ..=32 => 1,
                                        ..=64 => 2,
                                        _ => 3,
                                    };
                                    assert_eq!(plan.config.workgroup_count, [groups, 1, 1]);
                                    assert_eq!(
                                        plan.config.workgroup_size,
                                        [if cols <= 128 { 64 } else { 128 }, 1, 1]
                                    );
                                    assert!(plan.config.dynamic_shared_bytes > 0);
                                }
                                unsafe {
                                    modules
                                        .launch(&DATA, &stream, &<$ty>::ARGSORT, &index_args, &())
                                        .unwrap();
                                    modules
                                        .launch(&DATA, &stream, &<$ty>::KEYS, &key_args, &())
                                        .unwrap();
                                }
                                drop((indices_guard, keys_guard));
                                let actual_indices = stream.clone_dtoh(&indices).unwrap();
                                let actual_keys = stream.clone_dtoh(&keys).unwrap();
                                assert_eq!(
                                    actual_indices,
                                    expected_indices,
                                    "{} {cols} {options:?}",
                                    stringify!($ty)
                                );
                                assert_eq!(
                                    actual_keys.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                    expected_keys.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                    "{} {cols} {options:?}",
                                    stringify!($ty)
                                );
                            }
                        }
                        drop(source_guard);
                    }
                }};
            }
            check!(f32, |bits: u64| f32::from_bits((bits ^ (bits >> 32)) as u32));
            check!(f64, |bits: u64| f64::from_bits(bits));
            stream.synchronize().unwrap();
        }
    };
}
#[cfg(feature = "cuda")]
native_sort!(cuda_row_sort_matches_shared_cpu, cuda, CudaContext);
#[cfg(feature = "hip")]
native_sort!(hip_row_sort_matches_shared_cpu, hip, HipContext);

macro_rules! native_layernorm {
    ($test:ident,$backend:ident,$context:ident) => {
        #[test]
        #[ignore = "requires the named native device and CLUMSY_TEST_KERNEL_IMAGES"]
        fn $test() {
            use clumsy_kernels::{
                Modules,
                REDUCE,
                reduce::LayerNormPlan,
                $backend::$context,
            };
            let directory =
                std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("supply current native images explicitly");
            let context = $context::new(0).unwrap();
            let stream = context.new_stream().unwrap();
            let mut modules = Modules::with_images(
                context,
                Image::from_directory(std::path::Path::new(&directory)).unwrap(),
            )
            .unwrap();
            macro_rules! check {
                ($ty:ty,$tolerance:expr) => {{
                    for cols in [1usize, 4, 32, 33, 128, 129, 512, 513, 8192] {
                        for origin in [0usize, 1] {
                            let rows = 3;
                            let len = rows * cols;
                            let guard = 37 as $ty;
                            let input = (0..len + 4)
                                .map(|i| ((i % 29) as f64 / 17. - 0.8) as $ty)
                                .collect::<Vec<_>>();
                            let weights = (0..cols + 4)
                                .map(|i| (0.7 + (i % 7) as f64 / 13.) as $ty)
                                .collect::<Vec<_>>();
                            let biases = (0..cols + 4)
                                .map(|i| ((i % 5) as f64 / 19. - 0.2) as $ty)
                                .collect::<Vec<_>>();
                            let mut expected = vec![guard; len + 4];
                            let mut expected_stats = vec![<$ty>::NAN; rows * 2];
                            assert!(
                                [
                                    input.as_ptr() as usize,
                                    weights.as_ptr() as usize,
                                    biases.as_ptr() as usize,
                                    expected.as_ptr() as usize
                                ]
                                .iter()
                                .all(|p| p % 16 == 0)
                            );
                            let recipe = LayerNormPlan::new(rows, cols).unwrap();
                            let passes = unsafe {
                                recipe.bind(
                                    input.as_ptr().add(origin),
                                    weights.as_ptr().add(origin),
                                    biases.as_ptr().add(origin),
                                    expected.as_mut_ptr().add(origin),
                                    expected_stats.as_mut_ptr(),
                                    1e-5,
                                )
                            };
                            unsafe {
                                for (entry, args) in passes {
                                    entry.dispatch(args);
                                }
                            }
                            let source = stream.clone_htod(&input).unwrap();
                            let weight = stream.clone_htod(&weights).unwrap();
                            let bias = stream.clone_htod(&biases).unwrap();
                            let mut output = stream.clone_htod(&vec![guard; len + 4]).unwrap();
                            let mut scratch = stream.clone_htod(&vec![<$ty>::NAN; rows * 2]).unwrap();
                            let (source_address, source_guard) = source.device_ptr(&stream).unwrap();
                            let (weight_address, weight_guard) = weight.device_ptr(&stream).unwrap();
                            let (bias_address, bias_guard) = bias.device_ptr(&stream).unwrap();
                            let (output_address, output_guard) = output.device_ptr_mut(&stream).unwrap();
                            let (scratch_address, scratch_guard) = scratch.device_ptr_mut(&stream).unwrap();
                            let offset = (origin * size_of::<$ty>()) as u64;
                            let passes = recipe.bind(
                                (source_address + offset) as *const $ty,
                                (weight_address + offset) as *const $ty,
                                (bias_address + offset) as *const $ty,
                                (output_address + offset) as *mut $ty,
                                scratch_address as *mut $ty,
                                1e-5,
                            );
                            unsafe {
                                for (entry, args) in passes {
                                    modules.launch(&REDUCE, &stream, &entry, &args, &()).unwrap();
                                }
                            }
                            drop((
                                source_guard,
                                weight_guard,
                                bias_guard,
                                output_guard,
                                scratch_guard,
                            ));
                            let actual = stream.clone_dtoh(&output).unwrap();
                            let actual_stats = stream.clone_dtoh(&scratch).unwrap();
                            for (index, (&a, &b)) in actual
                                .iter()
                                .zip(&expected)
                                .chain(actual_stats.iter().zip(&expected_stats))
                                .enumerate()
                            {
                                assert!(
                                    (a as f64 - b as f64).abs() <= $tolerance * (1. + (b as f64).abs()),
                                    "{} {rows}x{cols} origin={origin} [{index}]: {a} != {b}",
                                    stringify!($ty)
                                );
                            }
                            assert!(
                                actual[..origin]
                                    .iter()
                                    .chain(&actual[origin + len..])
                                    .all(|&x| x == guard)
                            );
                        }
                    }
                }};
            }
            check!(f32, 2e-6);
            check!(f64, 2e-12);
            stream.synchronize().unwrap();
        }
    };
}
#[cfg(feature = "cuda")]
native_layernorm!(cuda_layernorm_matches_shared_cpu, cuda, CudaContext);
#[cfg(feature = "hip")]
native_layernorm!(hip_layernorm_matches_shared_cpu, hip, HipContext);

macro_rules! native_rmsnorm {
    ($test:ident,$backend:ident,$context:ident) => {
        #[test]
        #[ignore = "requires the named native device and CLUMSY_TEST_KERNEL_IMAGES"]
        fn $test() {
            use clumsy_compute::memory::Global;
            use clumsy_kernels::{
                Modules,
                REDUCE,
                reduce::arguments::{
                    NormArgs,
                    RowKernel,
                },
                $backend::$context,
            };
            let directory =
                std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("supply current native images explicitly");
            let context = $context::new(0).unwrap();
            let stream = context.new_stream().unwrap();
            let mut modules = Modules::with_images(
                context,
                Image::from_directory(std::path::Path::new(&directory)).unwrap(),
            )
            .unwrap();
            macro_rules! check {
                ($ty:ty,$minimum:expr,$tolerance:expr) => {{
                    for cols in [$minimum - 1, $minimum, $minimum + 1, $minimum * 2] {
                        for offset in 0..4 {
                            let (source_origin, weight_origin, output_origin) = (
                                (offset == 1) as usize,
                                (offset == 2) as usize,
                                (offset == 3) as usize,
                            );
                            let rows = 3;
                            let len = rows * cols;
                            let guard = 37 as $ty;
                            let input = (0..len + 4)
                                .map(|i| ((i % 29) as f64 / 17. - 0.8) as $ty)
                                .collect::<Vec<_>>();
                            let weights = (0..cols + 4)
                                .map(|i| (0.7 + (i % 7) as f64 / 13.) as $ty)
                                .collect::<Vec<_>>();
                            let mut expected = vec![guard; len + 4];
                            assert!(
                                [
                                    input.as_ptr() as usize,
                                    weights.as_ptr() as usize,
                                    expected.as_ptr() as usize
                                ]
                                .iter()
                                .all(|p| p % 16 == 0)
                            );
                            unsafe {
                                <$ty>::RMSNORM.dispatch(NormArgs {
                                    source: Global::new(input.as_ptr().add(source_origin)),
                                    weight: Global::new(weights.as_ptr().add(weight_origin)),
                                    bias: Global::new(core::ptr::null()),
                                    output: Global::new_mut(expected.as_mut_ptr().add(output_origin)),
                                    rows: rows as u64,
                                    cols: cols as u64,
                                    eps: 1e-6,
                                });
                            }
                            let source = stream.clone_htod(&input).unwrap();
                            let weight = stream.clone_htod(&weights).unwrap();
                            let mut output = stream.clone_htod(&vec![guard; len + 4]).unwrap();
                            let (source_address, source_guard) = source.device_ptr(&stream).unwrap();
                            let (weight_address, weight_guard) = weight.device_ptr(&stream).unwrap();
                            let (output_address, output_guard) = output.device_ptr_mut(&stream).unwrap();
                            let args = NormArgs {
                                source: Global::new(
                                    (source_address as usize + source_origin * size_of::<$ty>()) as *const $ty,
                                ),
                                weight: Global::new(
                                    (weight_address as usize + weight_origin * size_of::<$ty>()) as *const $ty,
                                ),
                                bias: Global::new(core::ptr::null()),
                                output: Global::new_mut(
                                    (output_address as usize + output_origin * size_of::<$ty>()) as *mut $ty,
                                ),
                                rows: rows as u64,
                                cols: cols as u64,
                                eps: 1e-6,
                            };
                            unsafe {
                                modules
                                    .launch(&REDUCE, &stream, &<$ty>::RMSNORM, &args, &())
                                    .unwrap();
                            }
                            drop((source_guard, weight_guard, output_guard));
                            let actual = stream.clone_dtoh(&output).unwrap();
                            for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                                assert!(
                                    (a as f64 - b as f64).abs() <= $tolerance * (1. + (b as f64).abs()),
                                    "{} {rows}x{cols} offset={offset} [{index}]: {a} != {b}",
                                    stringify!($ty)
                                );
                            }
                            assert!(
                                actual[..output_origin]
                                    .iter()
                                    .chain(&actual[output_origin + len..])
                                    .all(|&x| x == guard)
                            );
                        }
                    }
                }};
            }
            check!(f32, 512usize, 1e-6);
            check!(f64, 8192usize, 1e-12);
            stream.synchronize().unwrap();
        }
    };
}
#[cfg(feature = "cuda")]
native_rmsnorm!(cuda_rmsnorm_matches_shared_cpu, cuda, CudaContext);
#[cfg(feature = "hip")]
native_rmsnorm!(hip_rmsnorm_matches_shared_cpu, hip, HipContext);

macro_rules! native_cross_entropy {
    ($test:ident,$backend:ident,$context:ident) => {
        #[test]
        #[ignore = "requires the named native device and CLUMSY_TEST_KERNEL_IMAGES"]
        fn $test() {
            use clumsy_compute::memory::Global;
            use clumsy_kernels::{
                Modules,
                REDUCE,
                reduce::cross_entropy::{
                    CrossEntropyArgs,
                    CrossEntropyKernel,
                },
                $backend::$context,
            };
            let directory =
                std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("supply current native images explicitly");
            let context = $context::new(0).unwrap();
            let stream = context.new_stream().unwrap();
            let mut modules = Modules::with_images(
                context,
                Image::from_directory(std::path::Path::new(&directory)).unwrap(),
            )
            .unwrap();
            macro_rules! check {
                ($ty:ty,$atol:expr,$rtol:expr) => {{
                    for cols in [4095usize, 4096, 4097, 8192, 32769] {
                        for offset in 0..2 {
                            let labels = [0i64, -1, cols as i64 - 1, cols as i64, 1];
                            let rows = labels.len();
                            let guard = 37 as $ty;
                            let input = (0..rows * cols + 4)
                                .map(|i| ((i % 101) as f64 / 17. - 3.) as $ty)
                                .collect::<Vec<_>>();
                            assert_eq!(input.as_ptr() as usize % 16, 0);
                            let mut expected = vec![guard; rows + 2];
                            unsafe {
                                <$ty as CrossEntropyKernel<i64>>::FORWARD.dispatch(CrossEntropyArgs {
                                    logits: Global::new(input.as_ptr().add(offset)),
                                    labels: Global::new(labels.as_ptr()),
                                    grad: Global::new(core::ptr::null()),
                                    output: Global::new_mut(expected.as_mut_ptr().add(1)),
                                    rows: rows as u64,
                                    cols: cols as u64,
                                });
                            }
                            let source = stream.clone_htod(&input).unwrap();
                            let labels = stream.clone_htod(&labels).unwrap();
                            let mut output = stream.clone_htod(&vec![guard; rows + 2]).unwrap();
                            let (source_address, source_guard) = source.device_ptr(&stream).unwrap();
                            let (labels_address, labels_guard) = labels.device_ptr(&stream).unwrap();
                            let (output_address, output_guard) = output.device_ptr_mut(&stream).unwrap();
                            let args = CrossEntropyArgs {
                                logits: Global::new(
                                    (source_address as usize + offset * size_of::<$ty>()) as *const $ty,
                                ),
                                labels: Global::new(labels_address as *const i64),
                                grad: Global::new(core::ptr::null()),
                                output: Global::new_mut((output_address as usize + size_of::<$ty>()) as *mut $ty),
                                rows: rows as u64,
                                cols: cols as u64,
                            };
                            unsafe {
                                modules
                                    .launch(
                                        &REDUCE,
                                        &stream,
                                        &<$ty as CrossEntropyKernel<i64>>::FORWARD,
                                        &args,
                                        &(),
                                    )
                                    .unwrap();
                            }
                            drop((source_guard, labels_guard, output_guard));
                            let actual = stream.clone_dtoh(&output).unwrap();
                            for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                                if b.is_nan() {
                                    assert!(a.is_nan());
                                    continue;
                                }
                                assert!(
                                    (a as f64 - b as f64).abs() <= $atol + $rtol * (b as f64).abs(),
                                    "{} {cols} offset={offset} [{index}]: {a} != {b}",
                                    stringify!($ty)
                                );
                            }
                            assert_eq!((actual[0], actual[rows + 1]), (guard, guard));
                        }
                    }
                }};
            }
            check!(f32, 1e-6, 1e-5);
            check!(f64, 1e-11, 1e-12);
            stream.synchronize().unwrap();
        }
    };
}
#[cfg(feature = "cuda")]
native_cross_entropy!(cuda_cross_entropy_matches_shared_cpu, cuda, CudaContext);
#[cfg(feature = "hip")]
native_cross_entropy!(hip_cross_entropy_matches_shared_cpu, hip, HipContext);

macro_rules! native_indexing {
    (@configure cuda,$modules:ident,$entry:ident)=>{$modules.set_max_dynamic_shared_bytes(&INDEXING,&$entry,65536).unwrap();};
    (@configure hip,$modules:ident,$entry:ident)=>{};
    ($test:ident,$backend:ident,$context:ident)=>{
    #[test]
    #[ignore="requires the named native device and CLUMSY_TEST_KERNEL_IMAGES"]
    fn $test() {
        use clumsy_compute::DynLayout;
        use clumsy_kernels::{Modules,INDEXING,indexing::{IndexOp,PreparedIndex},$backend::{$context,}};
        let directory=std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("supply current native images explicitly");
        let context=$context::new(0).unwrap();let stream=context.new_stream().unwrap();
        let mut modules=Modules::with_images(context,Image::from_directory(std::path::Path::new(&directory)).unwrap()).unwrap();
        macro_rules! check {($ty:ty)=>{{
            for (count,source_count) in [(3usize,17usize),(257,259),(2049,67),(4096,4097),(8192,257),(8193,17),(3,17000),(3,0)] {
            for axis in 0..2 {for operation in [IndexOp::Scatter,IndexOp::ScatterAdd,IndexOp::IndexAdd] {
                let jobs=if axis==0 {5} else {3};let len=count*jobs;let guard=37 as $ty;
                let shape=|n|if axis==0 {[n,jobs]}else{[jobs,n]};
                let layout=|n|{let shape=shape(n);DynLayout::strided(&shape,&[shape[1]*2,2]).unwrap()};
                let vector=operation==IndexOp::IndexAdd;
                let indices_layout=if vector {DynLayout::strided(&[source_count],&[2]).unwrap()}else{layout(source_count)};
                let recipe=PreparedIndex::new(operation,&layout(source_count),&indices_layout,Some(&layout(count)),axis).unwrap();
                // Exact positive sums detect lost updates without imposing an atomic order.
                let input=(0..source_count*jobs*2+2).map(|i|if operation==IndexOp::ScatterAdd {((i/2)%7+1) as $ty}
                    else {[1e20 as $ty,3 as $ty,-1e20 as $ty,7 as $ty][(i/2)%4]}).collect::<Vec<_>>();
                let destinations=if operation==IndexOp::ScatterAdd && count==4096 {3}else{count};
                let ids=(0..source_count*if vector {1}else{jobs}*2+2).map(|i|match (i/2)%11 {
                    0=>i64::MAX,1=>-1,2=>count as i64,_=>((i/2)%destinations) as i64}).collect::<Vec<_>>();
                let base=(0..len*2+2).map(|i|if i%2==1 {((i/2)%13+2) as $ty}else{guard}).collect::<Vec<_>>();let mut expected=vec![guard;len+2];
                for lane in 0..jobs {
                    let at=|j|if axis==0 {j*jobs+lane}else{lane*count+j};
                    for j in 0..count {expected[1+at(j)]=base[1+2*at(j)];}
                    for j in 0..source_count {
                        let source=if axis==0 {j*jobs+lane}else{lane*source_count+j};
                        let id=ids[1+2*if vector {j}else{source}];if id<0 || id>=count as i64 {continue;}
                        let target=1+at(id as usize);let value=input[1+2*source];
                        expected[target]=if operation==IndexOp::Scatter {value}else{expected[target]+value};
                    }
                }
                let mut host=vec![guard;len+2];let entry=recipe.kernel::<i64,$ty>();
                let (first,second)=unsafe {recipe.passes(recipe.bind(input.as_ptr().add(1),ids.as_ptr().add(1),base.as_ptr().add(1),host.as_mut_ptr().add(1)))};
                for _ in 0..2 {unsafe {entry.dispatch(first);if let Some(second)=second {entry.dispatch(second);}}}
                assert_eq!(host.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),"CPU {} {count} {source_count} axis{axis} {operation:?}",stringify!($ty));
                let source=stream.clone_htod(&input).unwrap();let indices=stream.clone_htod(&ids).unwrap();let initial=stream.clone_htod(&base).unwrap();
                let metadata=stream.clone_htod(recipe.metadata()).unwrap();let mut output=stream.clone_htod(&vec![guard;len+2]).unwrap();
                let (source_address,source_guard)=source.device_ptr(&stream).unwrap();let (indices_address,indices_guard)=indices.device_ptr(&stream).unwrap();
                let (base_address,base_guard)=initial.device_ptr(&stream).unwrap();let (metadata_address,metadata_guard)=metadata.device_ptr(&stream).unwrap();
                let (output_address,output_guard)=output.device_ptr_mut(&stream).unwrap();
                let args=recipe.bind((source_address as usize+size_of::<$ty>()) as *const $ty,(indices_address+8) as *const i64,
                    (base_address as usize+size_of::<$ty>()) as *const $ty,(output_address as usize+size_of::<$ty>()) as *mut $ty).with_metadata(metadata_address as *const u64);
                native_indexing!(@configure $backend,modules,entry);
                let (first,second)=recipe.passes(args);
                assert_eq!(second.is_some(),operation==IndexOp::ScatterAdd && axis==0 && count==4096);
                let clumsy_kernels::launch::LaunchDecision::Run(plan)=modules.plan(&INDEXING,&entry,&first,&()).unwrap() else {panic!("nonempty indexing update")};
                if first.update_phase==0 && count<=8192 && source_count<17000 {assert!(plan.config.workgroup_size[1]>1);}
                for _ in 0..2 {unsafe {
                    modules.launch(&INDEXING,&stream,&entry,&first,&()).unwrap();
                    if let Some(second)=second {modules.launch(&INDEXING,&stream,&entry,&second,&()).unwrap();}
                }}
                drop((source_guard,indices_guard,base_guard,metadata_guard,output_guard));
                let actual=stream.clone_dtoh(&output).unwrap();
                assert_eq!(actual.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),"native {} {count} {source_count} axis{axis} {operation:?}",stringify!($ty));
            }}}
        }};}
        check!(f32);check!(f64);
        stream.synchronize().unwrap();
    }
};}
#[cfg(feature = "cuda")]
native_indexing!(cuda_indexing_matches_shared_cpu, cuda, CudaContext);
#[cfg(feature = "hip")]
native_indexing!(hip_indexing_matches_shared_cpu, hip, HipContext);
