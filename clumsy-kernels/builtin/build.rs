//! Only this optional build-time package owns the built-in CUDA artifact edges.
//! The parent can combine `built-in` and `cuda` with weak feature forwarding.
use std::{
    env,
    fs,
    path::PathBuf,
};
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // CPU-only feature combinations generate no named arms.
    let mut body = String::from(
        "#[allow(clippy::match_single_binding)]\npub fn ptx(name:&str)->Option<&'static str> {match name {\n",
    );
    // Exact Cargo dependency-directory keys supply the artifact inventory.
    // The dependency declarations are the inventory; there is no second export list.
    let mut packages: Vec<_> = env::vars_os()
        .filter_map(|(key, _)| {
            let key = key.to_str()?;
            let name = key.strip_prefix("CARGO_CDYLIB_DIR_CLUMSY_KERNELS_")?;
            (!name.is_empty() && name.bytes().all(|c| c.is_ascii_uppercase() || c == b'_'))
                .then(|| name.to_ascii_lowercase().replace('_', "-"))
        })
        .collect();
    packages.sort();
    packages.dedup();
    // The ordinary catalogue selects the slot, but packed entries are opt-in.
    packages.retain(|name| name != "ggml" || cfg!(feature = "ggml"));
    // Every file a family writes carries its name, so families are parsed and packaged
    // concurrently, on at most as many threads as Cargo allows jobs. Results keep the
    // package order, which fixes the order of the generated arms.
    let arms = bounded(&packages, |name| {
        let mut module = clumsy_kernels_artifact::ModuleBuilder::at(name, &out, &out).unwrap();
        module.cargo_ptx(&format!("clumsy-kernels-{name}")).unwrap();
        module.finish().unwrap();
        format!("    {name:?} => Some(include_str!({:?})),\n", format!("{name}.ptx"))
    });
    for arm in arms {
        body.push_str(&arm);
    }
    body.push_str("    _ => None,\n}}\n");
    fs::write(out.join("artifacts.rs"), body).unwrap();
}

/// Runs `work` once per item on at most `NUM_JOBS` threads and returns the results in
/// item order. A panic in any item is raised again here.
fn bounded<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    use std::sync::{
        Mutex,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    };
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|jobs| jobs.parse::<usize>().ok())
        .unwrap_or(1);
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        *slots[index].lock().unwrap() = Some(work(item));
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap().unwrap())
        .collect()
}
