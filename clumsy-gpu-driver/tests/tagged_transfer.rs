//! Separate sender process owns the source file. The receiver sees only
//! messages and verifies the final device allocation, not the staging bytes.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
use clumsy_gpu_driver::{
    Device,
    GpuBackend,
    TransferPool,
    file_io::{
        IoOptions,
        IoPolicy,
    },
};
use clumsy_runtime::{
    buf::ReadBuffers,
    fs::File,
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
    time::timeout,
};
use std::{
    error::Error,
    process::{
        Child,
        Command,
    },
    time::Duration,
};

type Test = Result<(), Box<dyn Error>>;
const ADDRESS: &str = "CLUMSY_TEST_TRANSFER_PEER";
const BYTES: usize = 2 << 20;
const TAG: u64 = 7;
const REGISTRATION: &str = "CLUMSY_TEST_TRANSFER_REGISTRATION";

fn payload() -> Vec<u8> {
    (0..BYTES).map(|i| (i % 251) as u8).collect()
}

#[test]
#[ignore = "internal peer process"]
fn sender() -> Test {
    let Ok(addr) = std::env::var(ADDRESS) else {
        return Ok(());
    };
    let ofi = std::env::var_os("CLUMSY_TEST_TRANSFER_OFI").is_some();
    clumsy_runtime::run(async {
        let policy = if ofi { Policy::RequireOfi } else { Policy::TcpOnly };
        let stream = TcpStream::connect(addr).await?;
        let ep = match std::env::var(REGISTRATION).as_deref() {
            Ok("Hmem") => TaggedEndpoint::open_with_device_memory(stream, policy, DeviceRegistration::Hmem).await?,
            Ok("DmaBuf") => TaggedEndpoint::open_with_device_memory(stream, policy, DeviceRegistration::DmaBuf).await?,
            _ => TaggedEndpoint::open(stream, policy).await?,
        };
        assert_eq!(ep.transport() == Transport::Ofi, ofi);
        let slots = ReadBuffers::new(BYTES, 1)?;
        let path = std::env::temp_dir().join(format!("tagged-source-{}", std::process::id()));
        std::fs::write(&path, payload())?;
        let file = File::open(&path).await?;
        std::fs::remove_file(path)?;
        let generation = file.metadata().await?;
        let failed = ep.send_from(TAG, file.region(1, BYTES)?, &slots).await;
        assert!(failed.result.is_err());
        assert_eq!(failed.report.completed_bytes, 0);
        for len in [4095, BYTES, BYTES] {
            let sent = ep
                .send_from(TAG, file.region(0, len)?.checked(generation)?, &slots)
                .await;
            sent.result?;
            assert_eq!(sent.report.completed_bytes, len);
            assert_eq!(sent.report.staged_bytes, len);
            assert!(sent.report.io.submitted());
            assert_eq!(slots.stats().checked_out, 0);
            ep.recv_tagged(1, vec![]).await.0?;
        }
        let echo = ep.recv_into(9, BYTES, slots.acquire(BYTES)?).await;
        echo.result?;
        assert!(echo.destination.as_bytes() == payload());
        ep.send_tagged(1, vec![]).await.0?;
        ep.recv_tagged(2, vec![]).await.0?;
        Ok(())
    })
}

struct Peer(Child);
impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn receive<B: GpuBackend>(policy: Policy, native: Option<DeviceRegistration>) -> Test {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let pool = TransferPool::new(stream.clone(), BYTES, 1)?;
    let buffer = stream.clone_htod(&vec![0x55u8; BYTES])?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(["--exact", "sender", "--ignored", "--nocapture"])
        .env(ADDRESS, listener.local_addr()?.to_string());
    if policy == Policy::RequireOfi {
        command.env("CLUMSY_TEST_TRANSFER_OFI", "1");
    } else {
        command.env_remove("CLUMSY_TEST_TRANSFER_OFI");
    }
    command.env_remove(REGISTRATION);
    if let Some(kind) = native {
        command.env(REGISTRATION, format!("{kind:?}"));
    }
    let mut peer = Peer(command.spawn()?);
    let stream_in = listener.accept().await?.0;
    let ep = match native {
        Some(kind) => TaggedEndpoint::open_with_device_memory(stream_in, policy, kind).await?,
        None => TaggedEndpoint::open(stream_in, policy).await?,
    };
    assert_eq!(ep.transport() == Transport::Ofi, policy == Policy::RequireOfi);
    eprintln!("{} {:?} {:?}", B::BACKEND.name(), ep.transport(), ep.ofi_info());
    assert_eq!(ep.device_registration(), native);
    let strict = IoOptions {
        policy: IoPolicy::DirectRequired,
        ..Default::default()
    };
    let options = if native.is_some() { strict } else { IoOptions::default() };
    if native.is_none() {
        let rejected = ep
            .recv_into(TAG, 4096, pool.destination(buffer.clone()).with_io_options(strict))
            .await;
        assert_eq!(rejected.result.unwrap_err().kind(), std::io::ErrorKind::Unsupported);
        assert_eq!(rejected.report.staged_bytes, 0);
    }
    let short = ep
        .recv_into(TAG, 4096, pool.destination(buffer.clone()).with_io_options(options))
        .await;
    assert!(short.result.is_err());
    let after = stream.clone_dtoh(&buffer)?;
    if native.is_some() {
        assert_eq!(short.report.completed_bytes, 4095);
        assert_eq!(short.report.staged_bytes, 0);
        assert_eq!(&after[..4095], &payload()[..4095]);
        assert!(after[4095..].iter().all(|&b| b == 0x55));
    } else {
        assert_eq!(short.report.staged_bytes, 4095);
        assert_eq!(short.report.completed_bytes, 0);
        assert!(after.iter().all(|&b| b == 0x55));
    }
    ep.send_tagged(1, vec![]).await.0?;
    let done = ep.recv_into(TAG, BYTES, short.destination).await;
    done.result?;
    let staged = if native.is_some() { 0 } else { BYTES };
    assert_eq!(done.report.fabric_registration, native);
    assert_eq!(done.report.staged_bytes, staged);
    assert_eq!(done.report.completed_bytes, BYTES);
    pool.acquire(BYTES)?.as_bytes_mut().fill(0);
    assert!(stream.clone_dtoh(&buffer)? == payload());
    ep.send_tagged(1, vec![]).await.0?;

    let second = stream.clone_htod(&vec![0x55u8; BYTES])?;
    if policy == Policy::RequireOfi && native.is_none() {
        let slots = ReadBuffers::new(BYTES, 1)?;
        let mapped = B::export_destination(&second)?.mapped(&slots);
        let done = ep.recv_into(TAG, BYTES, mapped).await;
        done.result?;
        assert_eq!(done.report.staged_bytes, BYTES);
        done.destination.export.close()?;
        slots.acquire(BYTES)?.as_bytes_mut().fill(0);
    } else {
        ep.recv_into(TAG, BYTES, pool.destination(second.clone()).with_io_options(options))
            .await
            .result?;
    }
    assert!(stream.clone_dtoh(&second)? == payload());
    ep.send_tagged(1, vec![]).await.0?;
    if native.is_none() {
        let rejected = pool.send_device(&ep, 9, second.clone(), strict).await;
        assert_eq!(rejected.result.unwrap_err().kind(), std::io::ErrorKind::Unsupported);
        assert_eq!(rejected.report.staged_bytes, 0);
    }
    let sent = pool.send_device(&ep, 9, second.clone(), options).await;
    sent.result?;
    assert_eq!(sent.report.fabric_registration, native);
    assert_eq!(sent.report.staged_bytes, staged);
    assert_eq!(sent.report.completed_bytes, BYTES);
    assert_eq!(pool.stats().checked_out, 0);
    drop(second.lease_write(0..BYTES)?);
    ep.recv_tagged(1, vec![]).await.0?;
    ep.send_tagged(2, vec![]).await.0?;
    assert!(peer.0.wait()?.success());
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP with CPU-mappable exports and tagged OFI"]
fn hip_ofi() -> Test {
    clumsy_runtime::run(timeout(
        Duration::from_secs(20),
        receive::<clumsy_gpu_driver::Hip>(Policy::RequireOfi, None),
    ))?
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_tcp() -> Test {
    clumsy_runtime::run(timeout(
        Duration::from_secs(20),
        receive::<clumsy_gpu_driver::Cuda>(Policy::TcpOnly, None),
    ))?
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a tagged OFI provider with ROCr HMEM registration on loopback"]
fn hip_fabric_hmem() -> Test {
    clumsy_runtime::run(timeout(
        Duration::from_secs(20),
        receive::<clumsy_gpu_driver::Hip>(Policy::RequireOfi, Some(DeviceRegistration::Hmem)),
    ))?
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a tagged OFI provider with ROCr DMA-BUF registration on loopback"]
fn hip_fabric_dmabuf() -> Test {
    clumsy_runtime::run(timeout(
        Duration::from_secs(20),
        receive::<clumsy_gpu_driver::Hip>(Policy::RequireOfi, Some(DeviceRegistration::DmaBuf)),
    ))?
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a tagged OFI provider with CUDA HMEM registration on loopback"]
fn cuda_fabric_hmem() -> Test {
    clumsy_runtime::run(timeout(
        Duration::from_secs(20),
        receive::<clumsy_gpu_driver::Cuda>(Policy::RequireOfi, Some(DeviceRegistration::Hmem)),
    ))?
}
