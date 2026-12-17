#![cfg(target_os = "linux")]

//! One test in a process of its own: it must be the first thing here to touch Rayon.

use clumsy_runtime::{
    Backend,
    Runtime,
    fork_rayon,
    run_blocking,
    spawn_rayon,
    topology::{
        CpuSet,
        Topology,
    },
};
use std::sync::{
    Arc,
    Mutex,
};

#[test]
fn pinning_the_event_loop_first_does_not_confine_ambient_rayon() {
    let topology = Topology::snapshot();
    let own = CpuSet::of_current_thread().unwrap();
    // What Rayon sizes its global pool from, read while this thread is wide:
    // the mask, or a control group's quota when that allows less.
    let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
    let cpu = topology.allowed.iter().next().unwrap();
    let mut runtime = Runtime::builder()
        .backend(Backend::Poll)
        .event_loop_cpu(cpu)
        .build()
        .unwrap();
    assert!(runtime.domain().is_none());
    let masks = Arc::new(Mutex::new(Vec::new()));
    let (pinned, workers, helper) = runtime.block_on(async {
        let pinned = CpuSet::of_current_thread().unwrap();
        // The process's first Rayon work, sent from the pinned thread.
        let fork = {
            let masks = masks.clone();
            fork_rayon(1 << 16, 1, move |_, _| {
                masks.lock().unwrap().push(CpuSet::of_current_thread().unwrap());
            })
        };
        fork.await.unwrap();
        let workers = spawn_rayon(rayon::current_num_threads).await.unwrap();
        let helper = run_blocking(|| CpuSet::of_current_thread().unwrap()).await.unwrap();
        (pinned, workers, helper)
    });
    assert_eq!(pinned, CpuSet::from_iter([cpu]), "the event loop runs on its CPU");
    assert_eq!(
        CpuSet::of_current_thread().unwrap(),
        own,
        "the thread has its mask back"
    );
    // Ambient Rayon was built from the thread's own mask, not from the one CPU.
    let masks = masks.lock().unwrap();
    assert!(!masks.is_empty());
    for mask in masks.iter() {
        assert_eq!(*mask, own);
    }
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        assert_eq!(workers, parallelism);
    }
    // A file worker started by the pinned thread has the process's CPUs.
    assert_eq!(helper, topology.allowed);
}
