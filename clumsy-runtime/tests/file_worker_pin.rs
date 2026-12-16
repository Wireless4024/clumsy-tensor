//! A file worker pinned inside a domain is not the thread whose mask ambient
//! Rayon takes. Rayon builds its global pool once per process, so this is the
//! only test here.
#![cfg(target_os = "linux")]

use clumsy_runtime::{
    Backend,
    Runtime,
    run_blocking,
    topology::{
        CpuSet,
        Topology,
    },
};

#[test]
fn the_first_rayon_use_from_a_file_worker_does_not_confine_ambient_rayon() {
    let topology = Topology::snapshot();
    let own = CpuSet::of_current_thread().unwrap();
    // The allowed CPUs of one core: as narrow as a domain gets.
    let core = topology
        .cores
        .iter()
        .map(|core| core.intersection(&topology.allowed))
        .find(|core| !core.is_empty())
        .unwrap_or_else(|| CpuSet::from_iter(topology.allowed.iter().take(1)));
    let mut runtime = Runtime::builder()
        .backend(Backend::Poll)
        .cpus(core.clone())
        .build()
        .unwrap();
    // Nothing in this process has touched Rayon's global pool until the file
    // worker asks it for its workers' masks.
    let (worker, ambient) = runtime.block_on(async {
        run_blocking(|| {
            (
                CpuSet::of_current_thread().unwrap(),
                rayon::broadcast(|_| CpuSet::of_current_thread().unwrap()),
            )
        })
        .await
        .unwrap()
    });
    assert_eq!(worker, core, "the file worker stays on the domain's CPUs");
    assert!(
        ambient.iter().all(|mask| *mask == own),
        "ambient Rayon runs on {ambient:?}, not on this thread's {own}"
    );
}
