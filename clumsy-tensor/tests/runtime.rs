use clumsy_tensor::block_on;
use std::{
    rc::Rc,
    sync::Mutex,
};

static SESSION: Mutex<()> = Mutex::new(());

#[test]
fn block_on_preserves_borrowed_local_outputs_and_error_values() {
    let _session = SESSION.lock().unwrap();
    let values = vec![1u8, 2, 3];
    let owner = Rc::new(7);
    let (borrowed, output_owner) = block_on(async {
        clumsy_runtime::yield_now().await;
        (values.as_slice(), owner.clone())
    });
    assert_eq!(borrowed.as_ptr(), values.as_ptr());
    assert!(Rc::ptr_eq(&owner, &output_owner));
    let error = String::from("original error");
    let result = block_on(async { Err::<(), _>(&error) });
    assert!(std::ptr::eq(result.unwrap_err(), &error));
}

#[cfg(feature = "fastrace")]
mod tracing {
    use super::*;
    use fastrace::{
        Span,
        collector::{
            Config,
            Reporter,
            SpanContext,
            SpanRecord,
        },
    };
    use std::{
        future::pending,
        sync::{
            Arc,
            atomic::{
                AtomicBool,
                Ordering,
            },
        },
    };

    struct Records(Arc<Mutex<Vec<SpanRecord>>>);
    impl Reporter for Records {
        fn report(&mut self, spans: Vec<SpanRecord>) {
            self.0.lock().unwrap().extend(spans);
        }
    }
    fn collect() -> Arc<Mutex<Vec<SpanRecord>>> {
        let records = Arc::new(Mutex::new(Vec::new()));
        fastrace::set_reporter(Records(records.clone()), Config::default());
        records
    }
    struct Child {
        dropped: Arc<AtomicBool>,
        _span: Span,
    }
    impl Drop for Child {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }
    fn detach_child(dropped: Arc<AtomicBool>) {
        // Context propagation is explicit: spawn itself does not capture it.
        let child = Child {
            dropped,
            _span: Span::enter_with_local_parent("pending.child"),
        };
        clumsy_runtime::spawn(async move {
            let _child = child;
            pending::<()>().await;
        })
        .detach();
    }

    #[test]
    fn wrapper_flushes_root_operations_and_child_teardown_before_returning() {
        let _session = SESSION.lock().unwrap();
        let records = collect();
        let dropped = Arc::new(AtomicBool::new(false));
        let context = block_on(async {
            let context = SpanContext::current_local_parent().unwrap();
            detach_child(dropped.clone());
            clumsy_runtime::yield_now().await;
            let value = clumsy_tensor::Tensor::from_slice(&[1f32, 2.], &[2]).unwrap();
            let result = value.add(&value).await.unwrap();
            assert_eq!(result.as_slice::<f32>().unwrap(), &[2., 4.]);
            context
        });
        assert!(dropped.load(Ordering::Acquire));
        assert!(SpanContext::current_local_parent().is_none());
        // No explicit flush: the entrypoint must include runtime cancellation.
        let records = records.lock().unwrap();
        let spans: Vec<_> = records
            .iter()
            .filter(|record| record.trace_id == context.trace_id)
            .collect();
        let root = spans
            .iter()
            .find(|record| record.name == "clumsy_tensor::block_on")
            .unwrap();
        for name in ["pending.child", "clumsy_tensor::tensor::add"] {
            let child = spans.iter().find(|record| record.name == name).unwrap();
            assert_eq!(child.parent_id, root.span_id);
        }
    }

    #[test]
    fn wrapper_preserves_existing_parent_and_unsampled_context_across_yields() {
        let _session = SESSION.lock().unwrap();
        let records = collect();
        for sampled in [true, false] {
            let context = SpanContext::random().sampled(sampled);
            let outer = Span::root("caller.root", context);
            let outer_context = SpanContext::from_span(&outer).unwrap();
            let parent = outer.set_local_parent();
            let inner_context = block_on(async {
                clumsy_runtime::yield_now().await;
                let inner = SpanContext::current_local_parent().unwrap();
                drop(Span::enter_with_local_parent("inside.wrapper"));
                inner
            });
            assert_eq!(inner_context.trace_id, context.trace_id);
            assert_eq!(inner_context.sampled, sampled);
            assert_eq!(SpanContext::current_local_parent(), Some(outer_context));
            assert!(
                !records
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|record| record.trace_id == context.trace_id),
                "the wrapper must not close the caller's live root"
            );
            drop(parent);
            drop(outer);
            fastrace::flush();
            let records = records.lock().unwrap();
            let spans: Vec<_> = records
                .iter()
                .filter(|record| record.trace_id == context.trace_id)
                .collect();
            if sampled {
                let wrapper = spans
                    .iter()
                    .find(|record| record.name == "clumsy_tensor::block_on")
                    .unwrap();
                assert_eq!(wrapper.parent_id, outer_context.span_id);
                let inner = spans.iter().find(|record| record.name == "inside.wrapper").unwrap();
                assert_eq!(inner.parent_id, wrapper.span_id);
            } else {
                assert!(spans.is_empty());
            }
        }
        assert!(SpanContext::current_local_parent().is_none());
    }

    #[test]
    fn wrapper_flushes_during_unwind_without_replacing_the_workload_panic() {
        let _session = SESSION.lock().unwrap();
        let records = collect();
        let dropped = Arc::new(AtomicBool::new(false));
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(async {
                detach_child(dropped.clone());
                clumsy_runtime::yield_now().await;
                std::panic::panic_any("original workload panic");
            });
        }))
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"original workload panic"));
        assert!(dropped.load(Ordering::Acquire));
        assert!(SpanContext::current_local_parent().is_none());
        let records = records.lock().unwrap();
        assert!(records.iter().any(|record| record.name == "clumsy_tensor::block_on"));
        assert!(records.iter().any(|record| record.name == "pending.child"));
    }
}
