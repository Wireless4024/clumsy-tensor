use clumsy_runtime::{
    AsyncReadAt,
    Backend,
    IoBuf,
    IoBufMut,
    Runtime,
};
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    io,
    rc::Rc,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    thread::{
        self,
        ThreadId,
    },
    time::Duration,
};

#[test]
fn synchronous_entry_occupies_the_outer_executor_thread() {
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio.block_on(async {
        let progressed = Arc::new(AtomicBool::new(false));
        let peer_progressed = progressed.clone();
        let peer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1)).await;
            peer_progressed.store(true, Ordering::Release);
        });
        tokio::task::yield_now().await;
        Runtime::builder()
            .backend(Backend::Poll)
            .build()
            .unwrap()
            .block_on(async {
                clumsy_runtime::time::sleep(Duration::from_millis(20)).await;
                assert!(!progressed.load(Ordering::Acquire));
            });
        peer.await.unwrap();
        assert!(progressed.load(Ordering::Acquire));
    });
}

struct LocalBuffer {
    bytes: Vec<u8>,
    dropped: Rc<Cell<usize>>,
    owner: ThreadId,
}
impl LocalBuffer {
    fn new(dropped: &Rc<Cell<usize>>) -> Self {
        Self {
            bytes: vec![0; 4],
            dropped: dropped.clone(),
            owner: thread::current().id(),
        }
    }
    fn check_thread(&self) {
        assert_eq!(thread::current().id(), self.owner);
    }
}
impl Drop for LocalBuffer {
    fn drop(&mut self) {
        self.check_thread();
        self.dropped.set(self.dropped.get() + 1);
    }
}
unsafe impl IoBuf for LocalBuffer {
    fn read_ptr(&self) -> *const u8 {
        self.check_thread();
        self.bytes.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.check_thread();
        self.bytes.len()
    }
}
unsafe impl IoBufMut for LocalBuffer {
    fn write_ptr(&mut self) -> *mut u8 {
        self.check_thread();
        self.bytes.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.check_thread();
        self.bytes.capacity()
    }
    unsafe fn set_init(&mut self, length: usize) {
        self.check_thread();
        if length > self.bytes.len() {
            unsafe { self.bytes.set_len(length) };
        }
    }
}

fn smoke(backend: Backend) {
    let mut runtime = Runtime::builder().backend(backend).task_budget(2).build().unwrap();
    if backend != Backend::Auto {
        assert_eq!(runtime.backend(), backend);
    }
    let path = std::env::temp_dir().join(format!("clumsy-nesting-{}-{backend:?}", std::process::id()));
    std::fs::write(&path, b"file").unwrap();
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let dropped = Rc::new(Cell::new(0));
    tokio.block_on(async {
        let (address_tx, address_rx) = tokio::sync::oneshot::channel();
        let peer = tokio::spawn(async move {
            let address: std::net::SocketAddr = address_rx.await.unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
            let stream = tokio::net::TcpStream::connect(address).await.unwrap();
            loop {
                stream.writable().await.unwrap();
                match stream.try_write(b"peer") {
                    Ok(4) => break,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                    other => panic!("unexpected small socket write: {other:?}"),
                }
            }
        });
        tokio::time::timeout(
            Duration::from_secs(2),
            runtime.nested(async {
                let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                address_tx.send(listener.local_addr().unwrap()).unwrap();
                let local = Rc::new(Cell::new(false));
                let child_local = local.clone();
                let child = clumsy_runtime::spawn(async move {
                    clumsy_runtime::time::sleep(Duration::from_millis(2)).await;
                    child_local.set(true);
                });
                let file = clumsy_runtime::fs::File::open(&path).await.unwrap();
                let (result, buffer) = file.read_at(LocalBuffer::new(&dropped), 0).await;
                assert_eq!(result.unwrap(), 4);
                assert_eq!(buffer.bytes, b"file");
                drop(buffer);
                let (stream, _) = listener.accept().await.unwrap();
                let (result, buffer) = stream.read(LocalBuffer::new(&dropped)).await;
                assert_eq!(result.unwrap(), 4);
                assert_eq!(buffer.bytes, b"peer");
                drop(buffer);
                // Foreign runtime futures can also be awaited from the nested root.
                tokio::time::sleep(Duration::from_millis(1)).await;
                child.await.unwrap();
                assert!(local.get());
            }),
        )
        .await
        .expect("Tokio and Clumsy must both keep progressing");
        peer.await.unwrap();
        assert_eq!(
            runtime
                .nested(async { clumsy_runtime::spawn(async { 17 }).await.unwrap() })
                .await,
            17
        );
    });
    assert_eq!(dropped.get(), 2);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn tokio_current_thread_drives_nested_poll_files_sockets_timers_and_local_tasks() {
    smoke(Backend::Poll);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires io_uring allowed by the host"]
fn tokio_current_thread_drives_nested_native_io_uring() {
    smoke(Backend::IoUring);
}

#[test]
fn public_nested_entry_preserves_borrowed_values() {
    let value = Rc::new(23);
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let returned = tokio.block_on(clumsy_runtime::nested(async {
        clumsy_runtime::time::sleep(Duration::from_millis(1)).await;
        &value
    }));
    assert!(Rc::ptr_eq(returned, &value));
}

#[test]
fn idle_embedding_sleeps_and_cancelled_local_owners_stay_local() {
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let dropped = Rc::new(Cell::new(0));
    let mut runtime = Runtime::builder().backend(Backend::Poll).build().unwrap();
    let polls = Cell::new(0);
    tokio.block_on(async {
        let pending = runtime.nested(async {
            let root = LocalBuffer::new(&dropped);
            let child = LocalBuffer::new(&dropped);
            clumsy_runtime::spawn(async move {
                let _child = child;
                std::future::pending::<()>().await;
            })
            .detach();
            clumsy_runtime::yield_now().await;
            let _root = root;
            std::future::pending::<()>().await;
        });
        let mut pending = Box::pin(pending);
        let counted = poll_fn(|cx| {
            polls.set(polls.get() + 1);
            pending.as_mut().poll(cx)
        });
        assert!(tokio::time::timeout(Duration::from_millis(30), counted).await.is_err());
        drop(pending);
        assert_eq!(dropped.get(), 2);
        assert!(
            polls.get() < 16,
            "idle nested runtime repeatedly polled: {}",
            polls.get()
        );
        assert!(std::panic::catch_unwind(|| clumsy_runtime::spawn(async {})).is_err());
        assert_eq!(runtime.nested(async { 31 }).await, 31);
    });
}

#[test]
fn localset_and_sibling_sessions_restore_their_contexts() {
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    tokio.block_on(local.run_until(async {
        let value = Rc::new(11);
        let first_value = value.clone();
        let first = tokio::task::spawn_local(clumsy_runtime::nested(async move {
            clumsy_runtime::time::sleep(Duration::from_millis(2)).await;
            clumsy_runtime::spawn(async move { *first_value }).await.unwrap()
        }));
        let second = clumsy_runtime::nested(async {
            let inner = clumsy_runtime::nested(async {
                clumsy_runtime::time::sleep(Duration::from_millis(1)).await;
                clumsy_runtime::spawn(async { 7 }).await.unwrap()
            })
            .await;
            assert_eq!(clumsy_runtime::spawn(async { 13 }).await.unwrap(), 13);
            inner
        });
        let (first, second) = futures_util::future::join(first, second).await;
        assert_eq!((first.unwrap(), second), (11, 7));
        assert_eq!(*value, 11);
    }));
}

#[test]
fn ready_clumsy_work_returns_control_to_tokio() {
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio.block_on(async {
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let progressed = Arc::new(AtomicBool::new(false));
        let peer_progress = progressed.clone();
        let peer = tokio::spawn(async move {
            started_rx.await.unwrap();
            peer_progress.store(true, Ordering::Release);
        });
        clumsy_runtime::nested(async {
            started_tx.send(()).unwrap();
            for _ in 0..256 {
                if progressed.load(Ordering::Acquire) {
                    break;
                }
                clumsy_runtime::yield_now().await;
            }
            assert!(
                progressed.load(Ordering::Acquire),
                "ready Clumsy work starved the outer task"
            );
        })
        .await;
        peer.await.unwrap();
    });
}
