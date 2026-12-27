//! Build this example for wasm32 and open `browser_cpu.html` in a browser.
//! Tensor handles stay on the runtime worker. Only owned inputs travel through Rayon.
#![cfg(any(target_arch = "wasm32", test))]

use clumsy_tensor::{
    Result,
    Tensor,
};

async fn weighted_sum(x: f32, y: f32) -> Result<f32> {
    let input = Tensor::from_slice(&[x, y], &[2])?;
    let weights = Tensor::from_slice(&[2.0f32, -1.0], &[2])?;
    let products = input.mul(&weights).await?;
    products.sum(.., false).await?.get::<f32>(&[])
}

async fn product(visit: extern "C" fn()) -> Result<Tensor> {
    // Exceed the default fixed threshold and include a scalar tail. In the
    // pool run, visit holds each producer until both workers have checked in.
    const LEN: usize = 262_145;
    let [a, b] = [1, 3].map(|scale| {
        clumsy_runtime::spawn_rayon(move || {
            visit();
            (0..LEN).map(|i| ((i * scale) % 101) as f32 - 50.0).collect::<Vec<_>>()
        })
    });
    let a = Tensor::from_vec(a.await?, &[LEN])?;
    let b = Tensor::from_vec(b.await?, &[LEN])?;
    a.mul(&b).await
}

extern "C" fn no_visit() {}

async fn check_mapping(visit: extern "C" fn()) -> Result<()> {
    // Recreate the inputs too: a damaged handoff must not become the reference.
    let inline = clumsy_runtime::PoolSelector::Inline.scope(product(no_visit)).await?;
    let product = product(visit).await?;
    assert!(product.as_slice::<f32>()?[..] == inline.as_slice::<f32>()?[..]);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
mod worker {
    use clumsy_runtime::BrowserTask;
    use std::{
        cell::{
            Cell,
            RefCell,
        },
        future::poll_fn,
        task::{
            Poll,
            Waker,
        },
    };

    #[link(wasm_import_module = "worker")]
    unsafe extern "C" {
        safe fn schedule();
        safe fn request_input();
        safe fn output(value: f32);
        safe fn visit();
    }

    enum Input {
        Waiting(Waker),
        Received(f32, f32),
    }

    thread_local! {
        static TASK: RefCell<Option<BrowserTask<()>>> = const { RefCell::new(None) };
        static INPUT: Cell<Option<Input>> = const { Cell::new(None) };
    }

    async fn compute(count: u32) {
        for _ in 0..count {
            let (x, y) = poll_fn(|cx| match INPUT.take() {
                Some(Input::Received(x, y)) => Poll::Ready((x, y)),
                previous => {
                    INPUT.set(Some(Input::Waiting(cx.waker().clone())));
                    if previous.is_none() {
                        request_input();
                    }
                    Poll::Pending
                }
            })
            .await;
            clumsy_runtime::cooperate().await;
            output(super::weighted_sum(x, y).await.expect("CPU Tensor arithmetic"));
        }
        super::check_mapping(visit)
            .await
            .expect("Rayon and inline multiplication");
    }

    // SAFETY: This example owns these export names and the scalar ABI used by browser_cpu.html.
    #[unsafe(no_mangle)]
    pub extern "C" fn clumsy_start(count: u32) {
        TASK.set(Some(BrowserTask::start(compute(count), schedule)));
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn clumsy_turn() -> bool {
        TASK.with_borrow_mut(|task| task.as_mut().expect("worker started").turn().is_some())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn clumsy_input(x: f32, y: f32) {
        let Some(Input::Waiting(waker)) = INPUT.replace(Some(Input::Received(x, y))) else {
            panic!("unexpected input");
        };
        waker.wake();
    }

    #[cfg(target_feature = "atomics")]
    mod pool {
        use clumsy_runtime::browser_rayon;

        #[link(wasm_import_module = "worker")]
        unsafe extern "C" {
            safe fn launch(index: usize);
            safe fn now() -> f64;
        }

        // SAFETY: browser_cpu.html owns the instances and these scalar entry points.
        #[unsafe(no_mangle)]
        pub extern "C" fn clumsy_worker_memory(stack: usize, tls: usize, align: usize) -> usize {
            browser_rayon::worker_memory(stack, tls, align)
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn clumsy_pool_init(workers: usize) {
            browser_rayon::init(workers.try_into().unwrap(), launch, now).expect("start Rayon");
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn clumsy_pool_run() {
            browser_rayon::run();
        }
    }
}

#[clumsy_tensor::test]
async fn reads_back_the_weighted_sum() {
    assert_eq!(weighted_sum(3.0, 4.0).await.unwrap(), 2.0);
    assert_eq!(weighted_sum(-1.5, 2.0).await.unwrap(), -5.0);
}

#[clumsy_tensor::test]
async fn rayon_matches_inline_mapping() {
    check_mapping(no_visit).await.unwrap();
}
