//! Construction-only Linear parameter policy. No initializer lookup belongs in forward.
use crate::{
    Fan,
    Init,
};
use std::future::Future;

clumsy_runtime::task_local! { static INITIALIZER: Init; }

/// Override newly created Linear **weights** while polling or dropping `work`.
/// The returned future owns the scope; creating it does not activate the recipe.
/// Nested awaited scopes restore the enclosing recipe on return or unwind, and
/// interleaved scopes remain independent. Cancellation drops `work` in its own
/// scope, even if never polled, then restores the caller's active recipe.
/// Bias, other parameters, optimizer buffers and LoRA factors are unaffected.
/// Existing weights are reused; a scope cannot relax checkpoint completeness.
///
/// Precedence: [`crate::VarBuilder::with_init`] > [`crate::LinearBuilder::with_weight_init`] >
/// innermost active scope >
/// Kaiming normal with fan-in and ReLU gain `sqrt(2)`. The explicit builder
/// override still applies to all requested parameters, including bias; use this
/// scope for matrix-only recipes. [`Init`] documents when to choose each recipe.
/// The factory reads the scope when construction executes, not when its builder
/// or future is created. Returned layers do not retain the scope.
/// No RNG stream is consumed by entering or leaving the scope.
///
/// ```
/// use clumsy_nn::*;
/// # clumsy_runtime::block_on(async {
/// let vb = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
/// let projection = with_linear_init(Init::Uniform { min: -0.1, max: 0.1 }, async {
///     linear(1, 1, vb.pp("uniform")).await
/// }).await?;
/// assert!(projection.weight().as_tensor()?.as_slice::<f32>()?.iter().all(|&x| (-0.1..0.1).contains(&x)));
/// let projection = linear(1, 1, vb.pp("default")).await?;
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
/// Directly awaited work sees the scope. Independently scheduled tasks and new
/// threads do not inherit it automatically; scope their futures explicitly.
/// The returned future is local (`!Send`, `!Sync`) and may borrow from its caller.
pub fn with_linear_init<F: Future>(init: Init, work: F) -> impl Future<Output = F::Output> {
    INITIALIZER.scope(init, work)
}

pub(super) fn weight_init() -> Init {
    INITIALIZER.try_with(|init| *init).unwrap_or(Init::KaimingNormal {
        fan: Fan::In,
        gain: std::f64::consts::SQRT_2,
    })
}

pub(super) fn bias_init(in_features: usize) -> Init {
    if in_features == 0 {
        return Init::Zeros;
    }
    let bound = 1. / (in_features as f64).sqrt();
    Init::Uniform {
        min: -bound,
        max: bound,
    }
}

// Init reads [out, in]. Only Kaiming distinguishes the two axes.
pub(super) fn transpose_fans(mut recipe: Init) -> Init {
    if let Init::KaimingNormal { fan, .. } | Init::KaimingUniform { fan, .. } = &mut recipe {
        *fan = match fan {
            Fan::In => Fan::Out,
            Fan::Out => Fan::In,
        };
    }
    recipe
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::pending,
        task::{
            Context,
            Waker,
        },
    };

    #[test]
    fn cancellation_drops_polled_and_unpolled_work_under_its_recipe() {
        struct Cleanup(Init);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                assert_eq!(weight_init(), self.0);
            }
        }
        let work = |init| {
            let cleanup = Cleanup(init);
            async move {
                let _cleanup = cleanup;
                pending::<()>().await;
            }
        };
        let default = weight_init();
        let mut cancelled = Box::pin(with_linear_init(Init::Zeros, work(Init::Zeros)));
        let unpolled = with_linear_init(
            Init::Uniform { min: 2., max: 3. },
            work(Init::Uniform { min: 2., max: 3. }),
        );
        assert!(
            cancelled
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        INITIALIZER.sync_scope(Init::Const(2f32.into()), || {
            drop(unpolled);
            drop(cancelled);
            assert_eq!(weight_init(), Init::Const(2f32.into()));
        });
        assert_eq!(weight_init(), default);
    }
}
