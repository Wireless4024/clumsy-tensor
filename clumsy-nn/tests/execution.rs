//! Count framework bookkeeping without numerical allocations or timing instrumentation.
use clumsy_nn::builtin;
use clumsy_nn::*;
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    hint::black_box,
};
struct Count;
thread_local! { static ACTIVE:Cell<bool>=const{Cell::new(false)}; static COUNTS:Cell<[usize;2]>=const{Cell::new([0;2])}; }
fn note(index: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|c| {
            let mut n = c.get();
            n[index] += 1;
            c.set(n);
        });
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(0);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(1);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
async fn measured(f: impl AsyncFnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|s| s.set(false));
        }
    }
    COUNTS.with(|s| s.set([0; 2]));
    ACTIVE.with(|s| s.set(true));
    let stop = Stop;
    f().await;
    drop(stop);
    COUNTS.with(Cell::get)
}
#[clumsy_compute_macros::test]
async fn prepared_graph_has_no_per_node_handle_allocation_or_name_lookup_work() -> Result<()> {
    let nodes = (0..64)
        .map(|i| {
            Ok(GraphNode {
                name: format!("n{i}"),
                module: builtin::Identity.spec()?,
                inputs: vec![if i == 0 {
                    ValueRef::input(0)
                } else {
                    ValueRef::node(format!("n{}", i - 1))
                }],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes,
        outputs: vec![ValueRef::node("n63")],
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::U32),
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let inputs = [
        Tensor::from_slice(&[7u32; 17], &[17])?,
        Tensor::from_slice(&[9u32; 257], &[257])?,
    ];
    let mut outputs = Vec::with_capacity(1);
    model
        .forward_into(std::slice::from_ref(&inputs[0]), &mut outputs, false)
        .await?;
    let counts = measured(async || {
        for i in 0..1000 {
            model
                .forward_into(std::slice::from_ref(&inputs[i % 2]), &mut outputs, false)
                .await
                .unwrap();
            black_box(outputs[0].numel());
        }
    })
    .await;
    // One erased future for the Graph and each node; no per-node handle buffers.
    assert_eq!(counts, [65_000, 65_000]);
    assert!(outputs[0].shares_storage(&inputs[1]));
    Ok(())
}
struct Fallible;
impl Module for Fallible {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::new(1, 1)
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, _: bool) -> Result<()> {
        outputs.push(inputs[0].apply(clumsy_compute::ops::UAdd(1f32)).await?);
        anyhow::ensure!(
            inputs[0].as_slice::<f32>()?[0] >= 0.,
            "intentional failure after output construction"
        );
        Ok(())
    }
}
#[clumsy_compute_macros::test]
async fn failed_nodes_drop_partial_work_and_leave_the_model_reusable() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register_factory("test.fallible", 1, |_, _, _| {
        Box::pin(async { Ok(DynModule::new(Fallible)) })
    })?;
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes: vec![GraphNode {
            name: "fallible".into(),
            module: ModuleSpec::new("test.fallible", 1, serde_json::json!({}))?,
            inputs: vec![ValueRef::input(0)],
        }],
        outputs: vec![ValueRef::node("fallible")],
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F32),
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let mut outputs = Vec::with_capacity(1);
    assert!(
        model
            .forward_into(&[Tensor::from_slice(&[-1f32], &[])?], &mut outputs, false)
            .await
            .is_err()
    );
    assert!(outputs.is_empty());
    model
        .forward_into(&[Tensor::from_slice(&[3f32], &[])?], &mut outputs, false)
        .await?;
    assert_eq!(outputs[0].as_slice::<f32>()?, [4.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn input_contracts_and_custom_output_count_are_enforced() -> Result<()> {
    struct Wrong;
    impl Module for Wrong {
        type Output = Vec<Tensor>;
        fn signature(&self) -> Signature {
            Signature::new(0, 1)
        }
        async fn forward_into(&self, _: &[Tensor], _: &mut Vec<Tensor>, _: bool) -> Result<()> {
            Ok(())
        }
    }
    assert!(DynModule::new(Wrong).forward(&[], false).await.is_err());
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec {
            dtype: Some(DType::F32),
            shape: Some(vec![None, Some(2)]),
            ..InputSpec::new("x")
        }],
        nodes: vec![],
        outputs: vec![ValueRef::input(0)],
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F32),
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert!(
        model
            .forward(&[Tensor::from_slice(&[0f32; 6], &[2, 3])?])
            .await
            .is_err()
    );
    assert!(
        model
            .forward(&[Tensor::from_slice(&[0u32; 6], &[3, 2])?])
            .await
            .is_err()
    );
    assert!(model.forward(&[Tensor::from_slice(&[0f32; 6], &[3, 2])?]).await.is_ok());
    Ok(())
}
