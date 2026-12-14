use clumsy_compute_macros::test;
use std::{
    cell::Cell,
    future::poll_fn,
    process::Command,
    rc::Rc,
    task::Poll,
};

async fn yield_once() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded {
            return Poll::Ready(());
        }
        yielded = true;
        cx.waker().wake_by_ref();
        Poll::Pending
    })
    .await
}

#[test]
async fn async_result_and_local_state() -> Result<(), std::io::Error> {
    let value = Rc::new(Cell::new(1));
    let borrowed = &value;
    yield_once().await;
    borrowed.set(async { Ok::<_, std::io::Error>(42) }.await?);
    assert_eq!(value.get(), 42);
    let local = value.clone();
    assert_eq!(clumsy_runtime::spawn(async move { local.get() }).await.unwrap(), 42);
    let file =
        clumsy_runtime::fs::File::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).await?;
    let (read, bytes) = clumsy_runtime::AsyncReadAt::read_at(&file, vec![0u8; 8], 0).await;
    assert_eq!(read?, 8);
    assert_eq!(&bytes, b"[package");
    Ok(())
}

#[test]
fn main_attribute_preserves_unit_and_result() {
    #[clumsy_compute_macros::main]
    async fn unit() {
        let value = Rc::new(Cell::new(1));
        let borrowed = &value;
        yield_once().await;
        borrowed.set(42);
        assert_eq!(value.get(), 42);
    }
    #[clumsy_compute_macros::main]
    async fn result() -> Result<(), &'static str> {
        yield_once().await;
        Err("entry point error")
    }
    unit();
    assert_eq!(result(), Err("entry point error"));
}

#[test]
fn synchronous_result() -> Result<(), std::io::Error> {
    Ok(())
}

#[test]
#[should_panic(expected = "async test panic")]
async fn async_should_panic() {
    yield_once().await;
    panic!("async test panic");
}

#[should_panic(expected = "sync test panic")]
#[test]
fn synchronous_should_panic() {
    panic!("sync test panic");
}

#[cfg(any())]
#[test]
async fn disabled_before_attribute() {
    unresolved();
}

#[test]
#[cfg(any())]
fn disabled_after_attribute() -> Undefined {
    unresolved()
}

#[test]
#[cfg_attr(all(), ignore = "also run in a child harness to check Result and ignore")]
async fn ignored_result() -> Result<(), &'static str> {
    yield_once().await;
    if std::env::var_os("CLUMSY_TEST_ATTRIBUTE_FAIL").is_some() {
        return Err("expected test failure");
    }
    Ok(())
}

#[test]
fn ignored_and_result_semantics_are_native() {
    // A Result error must fail the harness, but only when the ignored test runs.
    // Without this child-only flag the ignored test also passes when run manually.
    for run_ignored in [false, true] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "ignored_result"])
            .env("CLUMSY_TEST_ATTRIBUTE_FAIL", "1");
        if run_ignored {
            command.arg("--ignored");
        }
        let output = command.output().unwrap();
        assert_eq!(
            output.status.success(),
            !run_ignored,
            "stdout: {}\nstderr: {}",
            clumsy_simd::utf8::from_utf8_lossy(&output.stdout),
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
    }
}
