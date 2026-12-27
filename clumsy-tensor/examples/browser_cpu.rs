//! Build this example for wasm32 and open `browser_cpu.html` in a browser.
//! Only scalars cross the worker boundary. The tensors stay in WebAssembly memory.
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
}

#[clumsy_tensor::test]
async fn reads_back_the_weighted_sum() {
    assert_eq!(weighted_sum(3.0, 4.0).await.unwrap(), 2.0);
    assert_eq!(weighted_sum(-1.5, 2.0).await.unwrap(), -5.0);
}
