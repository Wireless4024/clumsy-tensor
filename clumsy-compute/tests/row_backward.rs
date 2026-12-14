//! Async graph recipes and synchronous kernel recipes share arithmetic order.
use clumsy_compute::ops::backward::row;

#[test]
fn scalar_and_async_row_recipes_agree() {
    let a = row::ScalarAlgebra::<f64>::new();
    let work = async {
        for x in [-3., -0., 0., 2., f64::INFINITY, f64::NAN] {
            let pairs = [
                (
                    row::softmax(&a, &x, &2., &0.25),
                    row::async_softmax(&a, &x, &2., &0.25).await,
                ),
                (
                    row::inverse_std(&a, &x, &4., &1e-5),
                    row::async_inverse_std(&a, &x, &4., &1e-5).await,
                ),
                (
                    row::normalized(&a, &x, &0., &2.),
                    row::async_normalized(&a, &x, &0., &2.).await,
                ),
                (
                    row::norm_input(&a, &x, &0., &0.5, &3., &2.),
                    row::async_norm_input(&a, &x, &0., &0.5, &3., &2.).await,
                ),
            ];
            for (scalar, asynchronous) in pairs {
                let (scalar, asynchronous) = (row::scalar(scalar), row::scalar(asynchronous));
                assert!(scalar.to_bits() == asynchronous.to_bits() || scalar.is_nan() && asynchronous.is_nan());
            }
        }
    };
    let mut work = core::pin::pin!(work);
    assert!(matches!(
        work.as_mut()
            .poll(&mut core::task::Context::from_waker(core::task::Waker::noop())),
        core::task::Poll::Ready(())
    ));
}
