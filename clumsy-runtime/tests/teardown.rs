//! Exercise cleanup through public runtime boundaries and real local ownership.
use clumsy_runtime::{
    Backend,
    Runtime,
    Teardown,
    register_teardown,
};
use std::{
    cell::Cell,
    future::{
        Future,
        pending,
    },
    io,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
    thread::{
        self,
        ThreadId,
    },
};

struct State {
    owner: ThreadId,
    ready: Cell<bool>,
    finished: Cell<bool>,
    work_error: Cell<Option<io::Error>>,
    polls: Cell<usize>,
    waits: Cell<usize>,
    drops: Cell<usize>,
}
impl State {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            owner: thread::current().id(),
            ready: Cell::new(false),
            finished: Cell::new(false),
            polls: Cell::new(0),
            work_error: Cell::new(None),
            waits: Cell::new(0),
            drops: Cell::new(0),
        })
    }
    fn local(&self) {
        assert_eq!(self.owner, thread::current().id());
    }
}

struct Resource {
    state: Rc<State>,
    followup: Option<Rc<State>>,
}
impl Resource {
    fn new(state: &Rc<State>) -> Rc<Self> {
        Rc::new(Self {
            state: state.clone(),
            followup: None,
        })
    }
}
impl Teardown for Resource {
    fn poll_finish(&self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.state.local();
        self.state.polls.set(self.state.polls.get() + 1);
        if self.state.finished.get() || self.state.ready.get() {
            self.state.finished.set(true);
            Poll::Ready(Ok(()))
        } else {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
    fn finish_blocking(&self) -> io::Result<()> {
        self.state.local();
        if !self.state.finished.replace(true) {
            self.state.waits.set(self.state.waits.get() + 1);
        }
        Ok(())
    }

    fn take_work_error(&self) -> Option<io::Error> {
        assert!(self.state.finished.get());
        self.state.work_error.take()
    }
}
impl Drop for Resource {
    fn drop(&mut self) {
        self.finish_blocking().unwrap();
        self.state.drops.set(self.state.drops.get() + 1);
        if let Some(state) = self.followup.take() {
            assert!(register_teardown(Resource::new(&state)));
        }
    }
}

fn runtime() -> Runtime {
    Runtime::builder().backend(Backend::Poll).build().unwrap()
}

#[test]
fn bare_polling_keeps_cleanup_with_the_outer_invocation() {
    for nested in [false, true] {
        let state = State::new();
        state.ready.set(true);
        let future = async {
            let owner = Resource::new(&state);
            clumsy_runtime::block_on_bare(async {
                clumsy_runtime::yield_now().await;
                assert!(register_teardown(owner.clone()));
            });
            assert!(
                !state.finished.get(),
                "bare completion must not drain the outer registry"
            );
            owner
        };
        let mut runtime = runtime();
        let owner = if nested {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(runtime.nested(future))
        } else {
            runtime.block_on(future)
        };
        assert!(state.finished.get());
        assert_eq!(state.drops.get(), 0, "the returned native owner remains alive");
        drop(owner);
        assert_eq!(state.drops.get(), 1);
    }
}

#[test]
fn standalone_drains_cleanup_created_by_child_and_resource_destructors() {
    let first = State::new();
    let second = State::new();
    struct RegisterOnDrop(Rc<Resource>);
    impl Drop for RegisterOnDrop {
        fn drop(&mut self) {
            assert!(register_teardown(self.0.clone()));
        }
    }
    let value = runtime().block_on(async {
        let owner = RegisterOnDrop(Rc::new(Resource {
            state: first.clone(),
            followup: Some(second.clone()),
        }));
        clumsy_runtime::spawn(async move {
            let _owner = owner;
            pending::<()>().await;
        })
        .detach();
        clumsy_runtime::yield_now().await;
        42
    });
    assert_eq!(value, 42);
    for state in [&first, &second] {
        assert_eq!(state.waits.get(), 1);
        assert_eq!(state.drops.get(), 1);
    }
}

#[test]
fn nested_normal_exit_drains_while_tokio_peer_progresses() {
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let state = State::new();
    let followup = State::new();
    followup.ready.set(true);
    tokio.block_on(async {
        let cleanup = clumsy_runtime::nested(async {
            let owner = Rc::new(Resource {
                state: state.clone(),
                followup: Some(followup.clone()),
            });
            assert!(register_teardown(owner));
            19
        });
        let peer = async {
            tokio::task::yield_now().await;
            assert!(state.polls.get() > 0, "cleanup began before the peer released it");
            assert_eq!(state.drops.get(), 0);
            state.ready.set(true);
        };
        let (answer, ()) = futures_util::future::join(cleanup, peer).await;
        assert_eq!(answer, 19);
    });
    for state in [&state, &followup] {
        assert!(state.polls.get() > 0);
        assert_eq!(state.waits.get(), 0, "normal drain must not use the blocking fallback");
        assert_eq!(state.drops.get(), 1);
    }
}

#[test]
fn pending_nested_drop_finishes_once_and_runtime_is_reusable() {
    let mut runtime = runtime();
    for root_finishes in [false, true] {
        let state = State::new();
        let mut nested = Box::pin(runtime.nested(async {
            assert!(register_teardown(Resource::new(&state)));
            if !root_finishes {
                pending::<()>().await;
            }
        }));
        assert!(
            nested
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert_eq!(state.drops.get(), 0);
        drop(nested);
        assert_eq!(state.waits.get(), 1);
        assert_eq!(state.drops.get(), 1);
        assert_eq!(runtime.block_on(async { 7 }), 7);
    }
}

#[test]
fn live_returned_owner_survives_and_reenrolls_without_duplicate_cleanup() {
    let mut runtime = runtime();
    let state = State::new();
    let owner = runtime.block_on(async {
        let owner = Resource::new(&state);
        for _ in 0..4 {
            assert!(register_teardown(owner.clone()));
        }
        owner
    });
    assert_eq!(state.drops.get(), 0);
    assert_eq!(Rc::strong_count(&owner), 1);
    assert_eq!(state.waits.get(), 1);
    state.finished.set(false);
    state.ready.set(true);
    let tokio = tokio::runtime::Builder::new_current_thread().build().unwrap();
    tokio.block_on(runtime.nested(async {
        for _ in 0..4 {
            assert!(register_teardown(owner.clone()));
        }
    }));
    assert_eq!(state.polls.get(), 1, "one registry entry per Rc");
    assert_eq!(state.waits.get(), 1);
    assert_eq!(Rc::strong_count(&owner), 1);
    state.finished.set(false);
    assert!(!register_teardown(owner.clone()), "no invocation remains active");
    drop(owner);
    assert_eq!(state.waits.get(), 2, "late Drop supplies the synchronous fallback");
    assert_eq!(state.drops.get(), 1);
}

#[test]
fn retired_resources_finish_during_a_long_lived_session() {
    let state = State::new();
    state.ready.set(true);
    runtime().block_on(async {
        assert!(register_teardown(Resource::new(&state)));
        for _ in 0..8 {
            clumsy_runtime::time::sleep(std::time::Duration::from_millis(1)).await;
            if state.drops.get() == 1 {
                break;
            }
        }
        assert_eq!(state.drops.get(), 1, "retirement must not wait for root exit");
    });
    assert_eq!(state.waits.get(), 0);
}

#[test]
fn failed_work_after_a_proven_drain_reports_the_error_and_releases_the_owner() {
    for nested in [false, true] {
        let state = State::new();
        state.ready.set(true);
        state.work_error.set(Some(io::Error::other("deferred work failed")));
        let mut runtime = runtime();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let work = async { assert!(register_teardown(Resource::new(&state))) };
            if nested {
                clumsy_runtime::block_on_bare(runtime.nested(work));
            } else {
                runtime.block_on(work);
            }
        }));
        let panic = result.unwrap_err();
        assert!(panic.downcast_ref::<String>().unwrap().contains("deferred work failed"));
        assert_eq!(state.drops.get(), 1);
        assert_eq!(runtime.block_on(async { 11 }), 11);
    }
}

#[test]
fn cleanup_failure_retains_owner_drains_peers_and_preserves_root_panic() {
    struct Failure(Rc<Cell<bool>>, bool);
    impl Teardown for Failure {
        fn poll_finish(&self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(self.finish_blocking())
        }
        fn finish_blocking(&self) -> io::Result<()> {
            assert!(!self.1, "cleanup panic fixture");
            Err(io::Error::other("no terminal completion proof"))
        }
    }
    impl Drop for Failure {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let mut runtime = runtime();
    for panic_cleanup in [false, true] {
        let failed_dropped = Rc::new(Cell::new(false));
        let peer = State::new();
        let result = catch_unwind(AssertUnwindSafe(|| {
            runtime.block_on(async {
                assert!(register_teardown(Resource::new(&peer)));
                assert!(register_teardown(Rc::new(Failure(
                    failed_dropped.clone(),
                    panic_cleanup
                ))));
                panic!("original root panic");
            })
        }));
        assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"original root panic"));
        assert!(!failed_dropped.get());
        assert_eq!(peer.drops.get(), 1);
        assert_eq!(runtime.block_on(async { 11 }), 11);
    }
}

#[test]
fn cleanup_destructor_panic_preserves_the_root_panic_and_finishes_peers() {
    struct PanickingDrop;
    impl Teardown for PanickingDrop {
        fn poll_finish(&self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn finish_blocking(&self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Drop for PanickingDrop {
        fn drop(&mut self) {
            panic!("cleanup destructor panic");
        }
    }
    for nested in [false, true] {
        let peer = State::new();
        let mut runtime = runtime();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let work = async {
                assert!(register_teardown(Resource::new(&peer)));
                assert!(register_teardown(Rc::new(PanickingDrop)));
                panic!("original root panic");
            };
            if nested {
                let mut session = std::pin::pin!(runtime.nested(work));
                let _ = session.as_mut().poll(&mut Context::from_waker(Waker::noop()));
            } else {
                runtime.block_on(work);
            }
        }));
        assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"original root panic"));
        assert_eq!(peer.drops.get(), 1);
        assert_eq!(runtime.block_on(async { 13 }), 13);
    }
}
