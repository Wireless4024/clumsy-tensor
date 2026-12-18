use clumsy_tensor::{
    BF16,
    Device,
    Result,
    Tensor,
    TensorMut,
};

async fn queued_update(operation: &str) -> Result<()> {
    let mut source = TensorMut::from_slice(&[1f32; 4], &[2, 2])?;
    let view = source.to_tensor();
    let rhs = Tensor::from_slice(&[2f32; 4], &[2, 2])?;
    let update = clumsy_runtime::spawn(async move { source.fill(3f32).await });
    let output = match operation {
        "add" => view.add(&rhs).await?,
        "unary" => view.apply(clumsy_compute::ops::UAdd(2f32)).await?,
        "matmul" => view.matmul(&rhs, None).await?,
        _ => unreachable!(),
    };
    update.await??;
    let expected = if operation == "matmul" { 12f32 } else { 5f32 };
    assert_eq!(output.as_slice::<f32>()?, &[expected; 4]);
    Ok(())
}

#[test]
fn binary_yields_before_taking_storage_guards() -> Result<()> {
    clumsy_runtime::run(queued_update("add"))
}

#[test]
fn unary_yields_before_taking_storage_guards() -> Result<()> {
    clumsy_runtime::run(queued_update("unary"))
}

#[test]
fn matmul_yields_before_taking_storage_guards() -> Result<()> {
    clumsy_runtime::run(queued_update("matmul"))
}

#[test]
fn narrow_matmul_yields_before_taking_storage_guards() -> Result<()> {
    clumsy_runtime::run(async {
        let mut source = TensorMut::from_slice(&[BF16::from_f32(1.); 4], &[2, 2])?;
        let view = source.to_tensor();
        let rhs = Tensor::from_slice(&[BF16::from_f32(2.); 4], &[2, 2])?;
        let update = clumsy_runtime::spawn(async move { source.fill(BF16::from_f32(3.)).await });
        let output = view.matmul(&rhs, None).await?;
        update.await??;
        assert_eq!(output.as_slice::<BF16>()?, &[BF16::from_f32(12.); 4]);
        Ok(())
    })
}

#[test]
fn zero_contraction_fp8_yields_before_filling_output() -> Result<()> {
    use clumsy_compute::encoding::ScaledF8E4M3FN;
    use clumsy_tensor::Fp8Scale;
    use std::{
        cell::Cell,
        rc::Rc,
    };

    clumsy_runtime::run(async {
        let lhs = Tensor::from_slice::<f32>(&[], &[2, 0])?;
        let rhs = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
            &Tensor::from_slice(&[1f32; 3], &[1, 3])?,
            Fp8Scale::Value(1.),
        )
        .await?
        .narrow(0, 0, 0)?;
        let ready = Rc::new(Cell::new(false));
        let changed = ready.clone();
        let peer = clumsy_runtime::spawn(async move { changed.set(true) });
        let output = clumsy_tensor::operation::linalg::scaled_mm(&lhs, &rhs, Fp8Scale::AbsMax).await?;
        assert!(
            ready.get(),
            "zero-contraction GEMM must cooperate before its output fill"
        );
        peer.await.unwrap();
        assert_eq!(output.as_slice::<f32>()?, &[0.; 6]);
        Ok(())
    })
}

#[test]
fn cpu_checkpoint_can_be_driven_by_another_executor() -> Result<()> {
    use std::{
        future::Future,
        sync::{
            Arc,
            atomic::{
                AtomicUsize,
                Ordering,
            },
        },
        task::{
            Context,
            Poll,
            Wake,
            Waker,
        },
    };
    struct WakeCount(AtomicUsize);
    impl Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn after_one_yield<T>(future: impl Future<Output = T>) -> T {
        let wakes = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        assert!(future.as_mut().poll(&mut cx).is_pending());
        assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
        let Poll::Ready(output) = future.as_mut().poll(&mut cx) else {
            panic!("foreign checkpoint should complete on its next poll");
        };
        assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
        output
    }
    after_one_yield(Device::Cpu.cooperate());
    let left = Tensor::from_slice(&[1f32, 2.], &[2])?;
    after_one_yield(left.device().cooperate());
    let right = Tensor::from_slice(&[3f32, 4.], &[2])?;
    let output = after_one_yield(left.add(&right));
    assert_eq!(output?.as_slice::<f32>()?, &[4f32, 6.]);
    Ok(())
}
