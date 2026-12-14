#![cfg(unix)]

use clumsy_runtime::{
    Backend,
    Runtime,
    io::readiness::PollFd,
    net::TcpStream,
    time::sleep,
};
use std::{
    future::{
        Future,
        poll_fn,
    },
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
    time::Duration,
};

fn runtime() -> Runtime {
    Runtime::builder().backend(Backend::Poll).build().unwrap()
}

#[derive(Default)]
struct Notification(AtomicUsize);
impl Wake for Notification {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn cancelled_readiness_releases_notification() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    runtime().block_on(async {
        let stream = TcpStream::from_std(socket).unwrap();
        let mut notifications = Vec::new();
        for _ in 0..256 {
            let notification = Arc::new(Notification::default());
            notifications.push(Arc::downgrade(&notification));
            let waker = Waker::from(notification);
            let mut cx = Context::from_waker(&waker);
            let mut pending = Box::pin(stream.peek(vec![0u8; 1]));
            assert!(pending.as_mut().poll(&mut cx).is_pending());
            drop(pending);
        }
        let retained = notifications.iter().filter(|state| state.strong_count() != 0).count();
        assert_eq!(retained, 0, "cancelled waits retain notifications on the idle socket");
        drop(stream);
    });
    drop(peer);
}

#[test]
fn pending_timer_moves_to_nested_runtime() {
    let mut outer = runtime();
    let mut inner = runtime();
    outer.block_on(async {
        let mut timer = Box::pin(sleep(Duration::from_millis(30)));
        poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        inner.block_on(with_watchdog(timer));
    });
}

async fn with_watchdog<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut watchdog = std::pin::pin!(sleep(Duration::from_secs(2)));
    poll_fn(|cx| {
        assert!(watchdog.as_mut().poll(cx).is_pending(), "operation lost its wakeup");
        future.as_mut().poll(cx)
    })
    .await
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires io_uring allowed by the host"]
fn native_ring_parks_without_file_io_and_switches_entry_modes() {
    use clumsy_runtime::{
        AsyncReadAt,
        fs::File,
    };
    use futures_util::FutureExt;
    use std::{
        io::Write,
        os::fd::AsRawFd,
    };
    // Keep the watchdog outside the runtime: an incorrectly uninterruptible
    // ring wait would also prevent a runtime-local watchdog from firing.
    let (done, observed) = std::sync::mpsc::channel();
    let owner = std::thread::spawn(move || {
        let mut runtime = Runtime::builder()
            .backend(Backend::IoUring)
            .io_entries(2)
            .build()
            .unwrap();
        assert_eq!(runtime.backend(), Backend::IoUring);
        let outer = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        for _ in 0..2 {
            let (reader, mut writer) = std::io::pipe().unwrap();
            let file = runtime.block_on(async {
                let deadline = std::time::Instant::now() + Duration::from_millis(5);
                clumsy_runtime::time::sleep_until(deadline).await;
                assert!(std::time::Instant::now() >= deadline);

                let (tx, rx) = futures_channel::oneshot::channel();
                let peer = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(5));
                    tx.send(7).unwrap();
                });
                assert_eq!(rx.await.unwrap(), 7);
                peer.join().unwrap();

                let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let peer = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(5));
                    std::net::TcpStream::connect(addr).unwrap()
                });
                listener.accept().await.unwrap();
                peer.join().unwrap();

                // A pipe opened as File makes read_at a delayed ring completion,
                // not socket readiness. Open itself completes on a staging worker.
                let path = format!("/proc/self/fd/{}", reader.as_raw_fd());
                File::open(path.as_ref()).await.unwrap()
            });
            // Drop an entered session with a live helper and issued native read.
            assert!(
                runtime
                    .nested(async { file.read_at(Vec::with_capacity(1), 0).await })
                    .now_or_never()
                    .is_none()
            );
            outer.block_on(async {
                let (request, mut commands) = tokio::sync::mpsc::unbounded_channel();
                let peer = tokio::spawn(async move {
                    while let Some(byte) = commands.recv().await {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        writer.write_all(&[byte]).unwrap();
                    }
                });
                runtime
                    .nested(async {
                        for byte in [73, 9] {
                            request.send(byte).unwrap();
                            let (count, bytes) = file.read_at(Vec::with_capacity(1), 0).await;
                            assert_eq!(count.unwrap(), 1);
                            assert_eq!(bytes, [byte]);
                        }
                    })
                    .await;
                drop(request);
                peer.await.unwrap();
            });
        }
        done.send(()).unwrap();
    });
    observed
        .recv_timeout(Duration::from_secs(5))
        .expect("lost idle wake or failed to drain the previous session");
    owner.join().unwrap();
}

#[test]
fn borrowed_poll_slots_are_bounded_and_withdraw_on_drop_or_ready() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    runtime().block_on(async {
        let retained = TcpStream::from_std(socket).unwrap();
        let stream = retained.clone();
        let mut notifications = Vec::new();
        for _ in 0..64 {
            let notification = Arc::new(Notification::default());
            notifications.push(Arc::downgrade(&notification));
            let wake = Waker::from(notification);
            assert!(stream.poll_peek(&mut Context::from_waker(&wake), &mut [0]).is_pending());
        }
        assert_eq!(
            notifications.iter().filter(|state| state.strong_count() != 0).count(),
            1
        );
        assert!(
            stream
                .poll_peek(&mut Context::from_waker(Waker::noop()), &mut [])
                .is_ready()
        );
        assert!(notifications.iter().all(|state| state.strong_count() == 0));
        let notification = Arc::new(Notification::default());
        let released = Arc::downgrade(&notification);
        let wake = Waker::from(notification);
        assert!(stream.poll_read(&mut Context::from_waker(&wake), &mut [0]).is_pending());
        drop(wake);
        drop(stream);
        assert_eq!(released.strong_count(), 0);
        assert!(retained.peer_addr().is_ok());
    });
    drop(peer);
}

#[test]
fn owned_peeks_on_the_same_handle_keep_independent_waiters() {
    use std::io::Write;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    runtime().block_on(async {
        let stream = TcpStream::from_std(socket).unwrap();
        let first = Arc::new(Notification::default());
        let second = Arc::new(Notification::default());
        let first_wake = Waker::from(first.clone());
        let second_wake = Waker::from(second.clone());
        let mut a = Box::pin(stream.peek(vec![0u8; 1]));
        let mut b = Box::pin(stream.peek(vec![0u8; 1]));
        assert!(a.as_mut().poll(&mut Context::from_waker(&first_wake)).is_pending());
        assert!(b.as_mut().poll(&mut Context::from_waker(&second_wake)).is_pending());
        peer.write_all(&[73]).unwrap();
        sleep(Duration::from_millis(2)).await;
        assert!(first.0.load(Ordering::Relaxed) != 0);
        assert!(second.0.load(Ordering::Relaxed) != 0);
        for pending in [a, b] {
            let (result, bytes) = pending.await;
            assert_eq!(result.unwrap(), 1);
            assert_eq!(bytes, [73]);
        }
    });
}

#[test]
fn reset_and_drop_release_timer_notifications_immediately() {
    runtime().block_on(async {
        for reset in [false, true] {
            let notification = Arc::new(Notification::default());
            let released = Arc::downgrade(&notification);
            let wake = Waker::from(notification);
            let mut timer = Box::pin(sleep(Duration::from_secs(60)));
            assert!(timer.as_mut().poll(&mut Context::from_waker(&wake)).is_pending());
            drop(wake);
            if reset {
                timer
                    .as_mut()
                    .reset(std::time::Instant::now() + Duration::from_secs(30));
                assert_eq!(released.strong_count(), 0);
            }
            drop(timer);
            assert_eq!(released.strong_count(), 0);
        }
    });
}

#[test]
fn timer_migration_survives_former_runtime_shutdown_on_another_thread() {
    let mut outer = runtime();
    let joined = outer.block_on(async {
        let mut timer = Box::pin(sleep(Duration::from_millis(200)));
        poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        let (ready, receiving) = std::sync::mpsc::sync_channel(0);
        let joined = std::thread::spawn(move || {
            runtime().block_on(async {
                poll_fn(|cx| {
                    assert!(timer.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                ready.send(()).unwrap();
                with_watchdog(timer).await;
            });
        });
        receiving.recv().unwrap();
        joined
    });
    joined.join().unwrap();
}

#[cfg(target_os = "linux")]
fn thread_cpu() -> Duration {
    let mut value = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut value) },
        0
    );
    Duration::new(value.tv_sec as u64, value.tv_nsec as u32)
}

#[cfg(target_os = "linux")]
#[test]
fn eof_descriptor_does_not_spin() {
    let (reader, peer) = std::os::unix::net::UnixStream::pair().unwrap();
    reader.set_nonblocking(true).unwrap();
    runtime().block_on(async {
        let reader = PollFd::new(reader).unwrap();
        drop(peer);
        let mut buffer = [0u8; 1];
        assert_eq!(poll_fn(|cx| reader.poll_read(cx, &mut buffer)).await.unwrap(), 0);
        let cpu = thread_cpu();
        sleep(Duration::from_millis(200)).await;
        let used = thread_cpu() - cpu;
        eprintln!("thread CPU during 200 ms idle: {used:?}");
        assert!(used < Duration::from_millis(50), "EOF source busy-spins: {used:?}");
        drop(reader);
    });
}
