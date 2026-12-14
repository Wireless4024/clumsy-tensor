//! Measure scheduling of a fixed set of runnable local tasks, without a channel.
use clumsy_runtime::{
    Runtime,
    spawn,
    yield_now,
};
use std::{
    error::Error,
    time::Instant,
};

async fn batch(tasks: usize, per_task: usize) {
    let handles: Vec<_> = (0..tasks)
        .map(|_| {
            spawn(async move {
                for _ in 0..per_task {
                    yield_now().await;
                }
            })
        })
        .collect();
    for handle in handles {
        handle.await.expect("yielding task failed");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [tasks, per_task] = args.as_slice() else {
        return Err("usage: scheduler_yield TASKS YIELDS_PER_TASK".into());
    };
    let tasks: usize = tasks.parse()?;
    let per_task: usize = per_task.parse()?;
    let yields = tasks
        .checked_mul(per_task)
        .filter(|&n| n != 0)
        .ok_or("invalid yield count")?;
    let mut runtime = Runtime::new()?;
    let elapsed = runtime.block_on(async {
        batch(tasks, per_task).await;
        let start = Instant::now();
        batch(tasks, per_task).await;
        start.elapsed()
    });
    println!(
        "backend={:?} tasks={tasks} yields={yields} elapsed_ns={} {:.2} Myields/s",
        runtime.backend(),
        elapsed.as_nanos(),
        yields as f64 / elapsed.as_secs_f64() / 1e6
    );
    Ok(())
}
