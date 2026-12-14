use crate::block_on;
use std::{
    cell::{
        Cell,
        RefCell,
    },
    future::{
        Future,
        pending,
        poll_fn,
    },
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    pin::Pin,
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
};

crate::task_local! {
    static VALUE: Rc<Cell<usize>>;
    /// An independent key, also exercising macro attributes and visibility.
    pub(super) static OTHER: Cell<bool>;
}

fn current() -> usize {
    VALUE.with(|value| value.get())
}
fn context(value: usize) -> Rc<Cell<usize>> {
    Rc::new(Cell::new(value))
}
fn poll<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}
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

// The same genuinely suspending, !Send workload runs under each supported driver.
async fn interleaved_scopes() {
    let left = context(1);
    let right = context(2);
    let first = VALUE.scope(left.clone(), async {
        assert!(VALUE.with(|value| Rc::ptr_eq(value, &left)));
        VALUE.with(|value| value.set(11));
        yield_once().await;
        assert_eq!(current(), 11);
        let result = VALUE
            .scope(context(3), async {
                assert_eq!(current(), 3);
                yield_once().await;
                VALUE.with(|value| value.set(33));
                yield_once().await;
                assert_eq!(current(), 33);
                Err::<(), _>("nested failure")
            })
            .await;
        assert_eq!(result, Err("nested failure"));
        assert_eq!(current(), 11);
        // Both the future and its output may borrow non-static local data.
        &left
    });
    let second = VALUE.scope(right.clone(), async {
        assert_eq!(current(), 2);
        VALUE.with(|value| value.set(22));
        yield_once().await;
        assert_eq!(current(), 22);
        yield_once().await;
        assert_eq!(current(), 22);
    });
    let unscoped = async {
        for _ in 0..4 {
            assert_eq!(VALUE.try_with(|value| value.get()), None);
            yield_once().await;
        }
    };
    // Merely constructing the wrappers must not install their contexts.
    assert_eq!(VALUE.try_with(|value| value.get()), None);
    let (output, (), ()) = futures_util::future::join3(first, second, unscoped).await;
    assert!(Rc::ptr_eq(output, &left));
    assert_eq!((left.get(), right.get()), (11, 22));
    assert_eq!(VALUE.try_with(|value| value.get()), None);
}

#[test]
fn interleaved_pending_futures_keep_separate_mutable_contexts() {
    block_on(interleaved_scopes());
}

#[test]
fn synchronous_scopes_allow_reentry_and_restore_on_unwind() {
    assert_eq!(
        VALUE.try_with(|_| panic!("absent access must not call the closure")),
        None::<()>
    );
    assert!(catch_unwind(current).is_err());
    VALUE.sync_scope(context(1), || {
        VALUE.with(|outer| {
            OTHER.sync_scope(Cell::new(true), || {
                VALUE.sync_scope(context(2), || {
                    assert_eq!(current(), 2);
                    assert!(OTHER.with(Cell::get));
                    assert_eq!(outer.get(), 1);
                });
                assert!(OTHER.with(Cell::get));
            });
            assert_eq!(OTHER.try_with(Cell::get), None);
            assert_eq!(current(), 1);
            let result = catch_unwind(AssertUnwindSafe(|| {
                VALUE.sync_scope(context(3), || panic!("sync scope panic"));
            }));
            assert!(result.is_err());
            assert_eq!(current(), 1);
        });
    });
    assert_eq!(VALUE.try_with(|value| value.get()), None);
}

struct DropProbe {
    expected: usize,
    seen: Rc<RefCell<Vec<usize>>>,
    panics: bool,
}
impl Drop for DropProbe {
    fn drop(&mut self) {
        let value = current();
        self.seen.borrow_mut().push(value);
        assert_eq!(value, self.expected);
        // Model a capture guard that restores ambient state from its destructor.
        VALUE.with(|value| value.set(999));
        if self.panics {
            panic!("destructor panic");
        }
    }
}

struct ReadyProbe(DropProbe);
impl Future for ReadyProbe {
    type Output = usize;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<usize> {
        Poll::Ready(self.0.expected)
    }
}

#[test]
fn completion_and_cancellation_drop_inner_futures_in_their_context() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    VALUE.sync_scope(context(100), || {
        for should_poll in [false, true] {
            let guard = DropProbe {
                expected: 7,
                seen: seen.clone(),
                panics: false,
            };
            let mut future = Box::pin(VALUE.scope(context(7), async move {
                let _guard = guard;
                pending::<()>().await;
            }));
            assert_eq!(current(), 100);
            if should_poll {
                assert!(poll(future.as_mut()).is_pending());
                assert_eq!(current(), 100);
            }
            drop(future);
            assert_eq!(current(), 100);
        }

        // A custom completed future can retain a guard after returning Ready.
        let mut future = Box::pin(VALUE.scope(
            context(8),
            ReadyProbe(DropProbe {
                expected: 8,
                seen: seen.clone(),
                panics: false,
            }),
        ));
        assert_eq!(poll(future.as_mut()), Poll::Ready(8));
        assert_eq!(*seen.borrow(), [7, 7, 8]);
        assert_eq!(current(), 100);
        drop(future);
        assert_eq!(current(), 100);
    });
    assert_eq!(*seen.borrow(), [7, 7, 8]);
    assert_eq!(VALUE.try_with(|value| value.get()), None);
}

#[test]
fn poll_and_destructor_panics_restore_the_enclosing_context() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    VALUE.sync_scope(context(100), || {
        let guard = DropProbe {
            expected: 7,
            seen: seen.clone(),
            panics: false,
        };
        let mut future = Box::pin(VALUE.scope(context(7), async move {
            let _guard = guard;
            yield_once().await;
            panic!("poll panic");
        }));
        assert!(poll(future.as_mut()).is_pending());
        assert_eq!(current(), 100);
        assert!(catch_unwind(AssertUnwindSafe(|| poll(future.as_mut()))).is_err());
        assert_eq!(current(), 100);
        drop(future);
        assert_eq!(current(), 100);

        let future = VALUE.scope(
            context(8),
            ReadyProbe(DropProbe {
                expected: 8,
                seen: seen.clone(),
                panics: true,
            }),
        );
        assert!(catch_unwind(AssertUnwindSafe(|| drop(future))).is_err());
        assert_eq!(current(), 100);
    });
    assert_eq!(*seen.borrow(), [7, 8]);
    assert_eq!(VALUE.try_with(|value| value.get()), None);
}

#[test]
fn tokio_local_contexts() {
    let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let tasks = tokio::task::LocalSet::new();
    runtime.block_on(tasks.run_until(async {
        interleaved_scopes().await;
        VALUE
            .scope(context(1), async {
                tokio::task::spawn_local(async {
                    assert_eq!(VALUE.try_with(|value| value.get()), None);
                })
                .await
                .unwrap();
                let output = tokio::task::spawn_local(VALUE.scope(context(2), async {
                    yield_once().await;
                    current()
                }))
                .await
                .unwrap();
                assert_eq!(output, 2);
                assert_eq!(current(), 1);
            })
            .await;
    }));
}

#[test]
fn owned_runtime_local_contexts() {
    crate::run(async {
        interleaved_scopes().await;
        VALUE
            .scope(context(1), async {
                crate::spawn(async {
                    assert_eq!(VALUE.try_with(|value| value.get()), None);
                })
                .await
                .unwrap();
                let output = crate::spawn(VALUE.scope(context(2), async {
                    yield_once().await;
                    current()
                }))
                .await
                .unwrap();
                assert_eq!(output, 2);
                assert_eq!(current(), 1);
            })
            .await;
    });
}
