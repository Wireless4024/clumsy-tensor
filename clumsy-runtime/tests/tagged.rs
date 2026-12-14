//! These loopbacks name the selected transport so falling back cannot pass an OFI test.
use clumsy_runtime::{
    Backend,
    IoBuf,
    IoBufMut,
    Runtime,
    buf::ReadBuffers,
    net::{
        TcpListener,
        TcpStream,
    },
    tagged::{
        DeviceRegistration,
        Policy,
        TaggedEndpoint,
        Transport,
    },
};
use futures_util::FutureExt;
use std::{
    io,
    process::{
        Child,
        Command,
    },
    time::Duration,
};
// Equal low 32 bits on wide providers; the highest usable bit distinguishes the messages.
fn match_tags(max: u64) -> (u64, u64) {
    (max ^ (1 << max.ilog2()), max)
}
fn run(backend: Backend, policy: Policy, child_policy: Policy, transport: Transport, nested: bool) -> io::Result<()> {
    let mut rt = Runtime::builder().backend(backend).build()?;
    struct Peer(Child);
    impl Drop for Peer {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let session = async {
        clumsy_runtime::time::timeout(Duration::from_secs(12), async {
            let l = TcpListener::bind("127.0.0.1:0").await?;
            let mut c = Command::new(std::env::current_exe()?);
            c.args(["--exact", "peer", "--ignored", "--nocapture"])
                .env("CLUMSY_TEST_TAGGED_PEER", l.local_addr()?.to_string())
                .env(
                    "CLUMSY_TEST_TAGGED_NATIVE",
                    if transport == Transport::Ofi { "1" } else { "0" },
                )
                .env("CLUMSY_TEST_TAGGED_POLICY", format!("{child_policy:?}"))
                .env(
                    "CLUMSY_TEST_TAGGED_RING",
                    if backend == Backend::IoUring { "1" } else { "0" },
                );
            if child_policy == Policy::Auto && transport == Transport::Tcp {
                c.env("FI_PROVIDER", "no_such_clumsy_test_provider");
            }
            let mut child = Peer(c.spawn()?);
            let stream = l.accept().await?.0;
            let ep = if nested {
                TaggedEndpoint::open(stream, policy).await?
            } else {
                let kind = if backend == Backend::IoUring {
                    DeviceRegistration::DmaBuf
                } else {
                    DeviceRegistration::Hmem
                };
                TaggedEndpoint::open_with_device_memory(stream, policy, kind).await?
            };
            assert_eq!(ep.transport(), transport);
            eprintln!("{transport:?}: max_tag = {:#x}", ep.max_tag());
            if transport == Transport::Tcp {
                assert_eq!(ep.max_tag(), u64::MAX);
                assert!(ep.ofi_info().is_none());
            } else {
                let info = ep.ofi_info().unwrap();
                eprintln!("{info:?}");
                if info.api_version < (1, 20) {
                    assert_ne!(info.device_registration, Some(DeviceRegistration::DmaBuf));
                }
            }
            if let Some(too_large) = ep.max_tag().checked_add(1) {
                assert_eq!(
                    ep.send_tagged(too_large, vec![]).await.0.unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
                assert_eq!(
                    ep.recv_tagged(too_large, vec![]).await.0.unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
            }
            let (a, b) = match_tags(ep.max_tag());
            let slots = ReadBuffers::new(8, 1)?;
            let slot = slots.acquire(8)?;
            let ptr = slot.read_ptr();
            let mut first = Box::pin(ep.recv_tagged(a, slot.slice_mut(1..6)));
            let mut second = Box::pin(ep.recv_tagged(b, Vec::with_capacity(6)));
            assert!(first.as_mut().now_or_never().is_none());
            assert!(second.as_mut().now_or_never().is_none());
            let cancel_slots = ReadBuffers::new(8, 1)?;
            let mut abandoned = Box::pin(ep.recv_tagged(999, cancel_slots.acquire(8)?));
            assert!(abandoned.as_mut().now_or_never().is_none());
            drop(abandoned);
            if transport == Transport::Ofi {
                // A cancel request is not a CQ completion.
                assert!(cancel_slots.try_acquire(8)?.is_none());
            }
            ep.send_tagged(0, vec![]).await.0?;
            let (n, view) = first.await;
            assert_eq!(n?, 5);
            assert_eq!(&*view, b"first");
            let (sent, view) = ep.send_tagged(7, view).await;
            sent?;
            let slot = view.into_inner();
            assert_eq!(slot.read_ptr(), ptr);
            // The peer sends `second` before `first`. Leave that receive unobserved
            // while posting new operations; retiring it must not cancel either one.
            let mut later = Box::pin(ep.recv_tagged(44, slot));
            let mut last = Box::pin(ep.recv_tagged(45, Vec::with_capacity(4)));
            assert!(later.as_mut().now_or_never().is_none());
            assert!(last.as_mut().now_or_never().is_none());
            let (n, bytes) = second.await;
            assert_eq!(n?, 6);
            assert_eq!(bytes, b"second");
            ep.send_tagged(8, vec![]).await.0?;
            let (n, slot) = later.await;
            assert_eq!(n?, 4);
            assert_eq!(&slot.as_slice()[..4], b"next");
            assert_eq!(slot.bytes_init(), 8);
            let (n, bytes) = last.await;
            assert_eq!(n?, 4);
            assert_eq!(bytes, b"last");
            let truncated = ep.recv_into(43, 1, slot).await;
            assert!(truncated.result.is_err());
            eprintln!(
                "truncation: {:?}, received {}",
                truncated.result, truncated.report.completed_bytes
            );
            // Compare with the byte actually overwritten. Framed TCP rejects
            // oversized frames before copying; an OFI provider may copy a prefix.
            let copied = truncated.destination.as_bytes()[0] == b'o';
            assert_eq!(truncated.report.completed_bytes, usize::from(copied));
            assert_eq!(truncated.destination.read_ptr(), ptr);
            let short = ep.recv_into(47, 5, truncated.destination).await;
            assert_eq!(short.result.unwrap_err().kind(), io::ErrorKind::InvalidData);
            assert_eq!(short.report.completed_bytes, 2);
            let exact = ep.recv_into(47, 5, short.destination).await;
            exact.result?;
            assert_eq!(&exact.destination.as_bytes()[..5], b"bytes");
            let empty = ep.recv_into(48, 0, exact.destination).await;
            empty.result?;
            drop(empty.destination);
            let mut pending = Box::pin(ep.recv_tagged(46, slots.acquire(8)?));
            assert!(pending.as_mut().now_or_never().is_none());
            ep.send_tagged(9, vec![]).await.0?;
            let (lost_peer, slot) = pending.await;
            assert!(lost_peer.is_err());
            assert_eq!(slot.read_ptr(), ptr);
            assert!(child.0.wait()?.success());
            drop(ep);
            assert!(cancel_slots.try_acquire(8)?.is_some());
            Ok(())
        })
        .await
        .expect("tagged session stalled")
    };
    if nested {
        tokio::runtime::Builder::new_current_thread()
            .build()?
            .block_on(rt.nested(session))
    } else {
        rt.block_on(session)
    }
}
#[test]
fn tcp_negotiation() -> io::Result<()> {
    run(Backend::Poll, Policy::Auto, Policy::Auto, Transport::Tcp, false)
}
#[test]
#[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
fn ofi_poll() -> io::Result<()> {
    run(
        Backend::Poll,
        Policy::RequireOfi,
        Policy::RequireOfi,
        Transport::Ofi,
        false,
    )
}
#[test]
#[ignore = "requires libfabric with FI_TAGGED, FI_WAIT_FD and io_uring"]
fn ofi_ring() -> io::Result<()> {
    run(
        Backend::IoUring,
        Policy::RequireOfi,
        Policy::RequireOfi,
        Transport::Ofi,
        false,
    )
}
#[test]
#[ignore = "requires native OFI and nested io_uring"]
fn ofi_nested() -> io::Result<()> {
    run(
        Backend::IoUring,
        Policy::RequireOfi,
        Policy::RequireOfi,
        Transport::Ofi,
        true,
    )
}
#[test]
#[ignore = "internal peer process"]
fn peer() -> io::Result<()> {
    let Ok(addr) = std::env::var("CLUMSY_TEST_TAGGED_PEER") else {
        return Ok(());
    };
    let backend = if std::env::var("CLUMSY_TEST_TAGGED_RING").unwrap() == "1" {
        Backend::IoUring
    } else {
        Backend::Poll
    };
    Runtime::builder().backend(backend).build()?.block_on(async {
        clumsy_runtime::time::timeout(Duration::from_secs(10), async {
            let pol = match std::env::var("CLUMSY_TEST_TAGGED_POLICY").unwrap().as_str() {
                "TcpOnly" => Policy::TcpOnly,
                "RequireOfi" => Policy::RequireOfi,
                _ => Policy::Auto,
            };
            let e = TaggedEndpoint::open(TcpStream::connect(addr).await?, pol).await?;
            assert_eq!(
                e.transport() == Transport::Ofi,
                std::env::var("CLUMSY_TEST_TAGGED_NATIVE").unwrap() == "1"
            );
            e.recv_tagged(0, vec![]).await.0?;
            clumsy_runtime::time::sleep(Duration::from_millis(25)).await;
            let (a, b) = match_tags(e.max_tag());
            e.send_tagged(b, &b"second"[..]).await.0?;
            e.send_tagged(a, &b"first"[..]).await.0?;
            let (n, echo) = e.recv_tagged(7, Vec::with_capacity(5)).await;
            assert_eq!(n?, 5);
            assert_eq!(echo, b"first");
            e.send_tagged(43, &b"oversize"[..]).await.0?;
            e.recv_tagged(8, vec![]).await.0?;
            e.send_tagged(44, &b"next"[..]).await.0?;
            e.send_tagged(45, &b"last"[..]).await.0?;
            let slots = ReadBuffers::new(5, 1)?;
            let denied = e.send_from(47, b"oversized", &slots).await;
            assert!(denied.result.is_err());
            e.send_from(47, b"hi", &slots).await.result?;
            e.send_from(47, b"bytes", &slots).await.result?;
            e.send_from(48, b"", &slots).await.result?;
            assert_eq!(slots.stats().peak_checked_out, 1);
            e.recv_tagged(9, vec![]).await.0?;
            Ok(())
        })
        .await
        .expect("peer stalled")
    })
}
