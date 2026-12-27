//! The selector by which a Rayon submission finds its pool.

use crate::{
    domain::Domain,
    rayon_task::RayonError,
};
use std::{
    future::Future,
    sync::Arc,
};

crate::task_local! { static SCOPED: PoolSelector; }

/// Which pool runs a submission.
///
/// [`fork_rayon`](crate::fork_rayon) and [`spawn_rayon`](crate::spawn_rayon)
/// use [`Self::Inherit`]; their `_on` forms and [`Self::install`] take any
/// selector.
///
/// A worker of one pool does not issue work it would wait for in another
/// pool: a fork or an [`install`](Self::install) that would make it wait
/// reports [`RayonError::ForeignWorker`], because pools that wait for each
/// other can deadlock. Issue work that spans pools from runtime tasks, which
/// await. The check is made where the work is issued; a
/// [`RayonFork`](crate::RayonFork) still waits wherever it is dropped.
#[derive(Clone, Debug, Default)]
pub enum PoolSelector {
    /// The calling thread, before the call returns. A fork is one share.
    Inline,
    /// The first of these that applies:
    ///
    /// 1. on a Rayon worker, that worker's pool;
    /// 2. the selector of an enclosing [`scope`](Self::scope) or [`sync_scope`](Self::sync_scope), unless it is
    ///    `Inherit` itself;
    /// 3. the domain of the entered [`Runtime`](crate::Runtime);
    /// 4. ambient Rayon, so code without a runtime keeps working.
    #[default]
    Inherit,
    /// The pool of this domain and no other. [`RayonError::PoolGone`] once
    /// the domain's runtime has ended; it never falls back to another pool.
    Bound(Domain),
    /// Ordinary Rayon: the current pool on a Rayon worker, the global pool
    /// elsewhere. It promises no placement. On `wasm32` without a worker
    /// pool, Clumsy runs these submissions inline.
    Ambient,
}

/// Where a selector sends a submission from the calling thread, now.
pub(crate) enum Target {
    Inline,
    /// Rayon's own choice: the current worker's pool, or the global pool.
    Current,
    Pool(Arc<rayon::ThreadPool>),
}

impl Target {
    /// How many workers the target has. Asking Rayon starts its global pool
    /// when the calling thread is no worker.
    pub(crate) fn workers(&self) -> usize {
        match self {
            Self::Inline => 1,
            Self::Current => rayon::current_num_threads(),
            Self::Pool(pool) => pool.current_num_threads(),
        }
    }

    /// The pool to submit to, when the calling thread may wait for it:
    /// `None` when the calling thread is one of its workers and runs the
    /// work itself.
    pub(crate) fn awaited(&self) -> Result<Option<&rayon::ThreadPool>, RayonError> {
        match self {
            Self::Inline | Self::Current => Ok(None),
            Self::Pool(pool) if pool.current_thread_index().is_some() => Ok(None),
            Self::Pool(_) if rayon::current_thread_index().is_some() => Err(RayonError::ForeignWorker),
            Self::Pool(pool) => Ok(Some(pool)),
        }
    }
}

impl PoolSelector {
    // Resolve once for a sequence of submissions, without retaining a live pool.
    pub(crate) fn inherited_off_worker() -> Self {
        match SCOPED.try_with(Clone::clone) {
            Some(Self::Inherit) | None => crate::driver::domain().map_or(Self::Ambient, Self::Bound),
            Some(scoped) => scoped,
        }
    }

    pub(crate) fn target(&self) -> Result<Target, RayonError> {
        match self {
            Self::Inline => Ok(Target::Inline),
            #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
            Self::Ambient if crate::browser_rayon::ready() => Ok(Target::Current),
            // Rayon's single-thread fallback can queue a spawn with nobody
            // to drive it while the caller awaits the result.
            Self::Ambient if cfg!(target_arch = "wasm32") => Ok(Target::Inline),
            Self::Ambient => Ok(Target::Current),
            Self::Bound(domain) => domain.pool().map(Target::Pool),
            Self::Inherit if rayon::current_thread_index().is_some() => Self::Ambient.target(),
            Self::Inherit => Self::inherited_off_worker().target(),
        }
    }

    /// The domain whose pool this selector sends work to from the calling
    /// thread, by the same steps as the submission itself. `None` when the
    /// work stays on the calling thread or goes to ambient Rayon, neither of
    /// which is a domain.
    ///
    /// A block of memory allocated for the work belongs with that domain:
    /// its workers write the block, and its [memory policy] places it.
    ///
    /// [memory policy]: Domain::memory_policy
    pub fn domain(&self) -> Option<Domain> {
        match self {
            Self::Inline | Self::Ambient => None,
            Self::Bound(domain) => Some(domain.clone()),
            Self::Inherit if rayon::current_thread_index().is_some() => crate::domain::seat_domain(),
            Self::Inherit => match Self::inherited_off_worker() {
                Self::Bound(domain) => Some(domain),
                _ => None,
            },
        }
    }

    /// Run `future` with this selector as what [`Self::Inherit`] finds at its
    /// second step. The scope covers the future's own polls and its drop. A
    /// task the future spawns is outside it and starts from its runtime's
    /// domain. A scope of `Inherit` lifts an enclosing scope.
    ///
    /// The returned future is not `Send`, whatever `future` is: it belongs
    /// to the thread that polls it, as a Clumsy task does.
    pub fn scope<F: Future>(self, future: F) -> impl Future<Output = F::Output> {
        SCOPED.scope(self, future)
    }

    /// Run `work` with this selector as what [`Self::Inherit`] finds at its
    /// second step, as [`Self::scope`] does for a future.
    pub fn sync_scope<R>(self, work: impl FnOnce() -> R) -> R {
        SCOPED.sync_scope(self, work)
    }

    /// Run `work` in the selected pool and wait for it, so that the parallel
    /// iterators, `join` and `scope` calls inside it use that pool.
    ///
    /// The calling thread blocks until `work` returns; a panic in `work`
    /// resumes on it. [`Self::Inline`] and ambient Rayon call `work` where
    /// they stand: Rayon then sends its parallel calls to the current pool or
    /// the global one, so a caller that must not leave its thread makes no
    /// such calls under `Inline`.
    pub fn install<R: Send>(&self, work: impl FnOnce() -> R + Send) -> Result<R, RayonError> {
        let target = self.target()?;
        Ok(match target.awaited()? {
            Some(pool) => pool.install(work),
            None => work(),
        })
    }
}
