use super::*;
use crate::{
    Backend,
    Runtime,
};
use futures_util::FutureExt;
use std::time::Duration;

// Drive both endpoints through the public Rust APIs. Native verification also
// checks the SQEs actually published, rather than inferring a route from timing.
fn loopback(backend: Backend) -> io::Result<()> {
    let mut rt = Runtime::builder().backend(backend).build()?;
    assert_eq!(rt.backend(), backend);
    let (a, b) = rt.block_on(async {
        crate::time::timeout(Duration::from_secs(3), async {
            let l = TcpListener::bind("127.0.0.1:0").await?;
            let c = TcpStream::connect(l.local_addr()?).await?;
            let (s, peer) = l.accept().await?;
            assert_eq!(peer, c.local_addr()?);
            let msg = b"ring or readiness".to_vec();
            c.write_all(msg.clone()).await.0?;
            c.shutdown(Shutdown::Write)?;
            let (n, data) = s.read_to_end(Vec::new()).await;
            assert_eq!(n?, msg.len());
            assert_eq!(data, msg);
            let a = UdpSocket::bind("127.0.0.1:0").await?;
            let b = UdpSocket::bind("127.0.0.1:0").await?;
            // Cancel a receive on an idle socket, then cross the runtime drain
            // boundary before sending again. Cancellation itself is not a fence.
            let mut pending = Box::pin(b.recv_from(Vec::with_capacity(8)));
            assert!(pending.as_mut().now_or_never().is_none());
            #[cfg(target_os = "linux")]
            if backend == Backend::IoUring {
                let ring = crate::driver::uring().unwrap();
                while !ring
                    .borrow()
                    .published_opcodes
                    .contains(&u32::from(opcode::RecvMsg::CODE))
                {
                    crate::yield_now().await;
                }
            }
            drop(pending);
            Ok::<_, io::Error>((a, b))
        })
        .await
        .expect("socket setup or cancellation stalled")
    })?;
    rt.block_on(async {
        crate::time::timeout(Duration::from_secs(3), async {
            let src = a.local_addr()?;
            let dst = b.local_addr()?;
            for (packet, capacity) in [
                (&b"hello"[..], 5),
                (&b"oversize"[..], 3),
                (&b""[..], 0),
                (&b"x"[..], 0),
                (&b"tail"[..], 8),
            ] {
                let (send, original) = a.send_to(packet.to_vec(), dst).await;
                assert_eq!(send?, packet.len());
                assert_eq!(original, packet);
                let (read, bytes) = b.recv_from(Vec::with_capacity(capacity)).await;
                let copied = packet.len().min(capacity);
                assert_eq!(
                    read?,
                    Datagram {
                        len: copied,
                        source: src,
                        truncated: packet.len() > capacity
                    }
                );
                assert_eq!(bytes, &packet[..copied]);
            }
            #[cfg(target_os = "linux")]
            if backend == Backend::IoUring {
                let ring = crate::driver::uring().unwrap();
                let ring = ring.borrow();
                for code in [
                    opcode::Accept::CODE,
                    opcode::Connect::CODE,
                    opcode::Send::CODE,
                    opcode::Recv::CODE,
                    opcode::SendMsg::CODE,
                    opcode::RecvMsg::CODE,
                ] {
                    assert!(
                        ring.published_opcodes.contains(&u32::from(code)),
                        "socket opcode {code} not published"
                    );
                }
            }
            Ok(())
        })
        .await
        .expect("UDP receive or socket reuse stalled")
    })
}
#[test]
fn readiness_tcp_udp_loopback() -> io::Result<()> {
    loopback(Backend::Poll)
}
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native io_uring socket operations"]
fn native_tcp_udp_loopback() -> io::Result<()> {
    loopback(Backend::IoUring)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native io_uring receive"]
fn native_owned_read_below_low_water_mark() -> io::Result<()> {
    use std::{
        io::Write,
        os::fd::AsRawFd,
    };
    Runtime::builder().backend(Backend::IoUring).build()?.block_on(async {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let mut client = std::net::TcpStream::connect(listener.local_addr()?)?;
        let (s, _) = listener.accept()?;
        let low: libc::c_int = 8;
        // Linux expects a pointer to an int and copies it during setsockopt.
        if unsafe {
            libc::setsockopt(
                s.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_RCVLOWAT,
                (&raw const low).cast(),
                std::mem::size_of_val(&low) as _,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        let server = TcpStream::from_std(s)?;
        client.write_all(b"x")?;
        crate::time::timeout(Duration::from_secs(3), async {
            let (peek, bytes) = server.peek(Vec::with_capacity(1)).await;
            assert_eq!(peek?, 1);
            assert_eq!(bytes, b"x");
            let (read, bytes) = server.read(bytes).await;
            assert_eq!(read?, 1);
            assert_eq!(bytes, b"x");
            Ok(())
        })
        .await
        .expect("already queued byte required POLLIN")
    })
}
