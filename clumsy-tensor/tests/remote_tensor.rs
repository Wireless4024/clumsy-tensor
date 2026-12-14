//! Two processes, no shared payload. Only the sender opens the file and only
//! the receiver opens the GPU. Require real RxM even on a machine without a NIC.
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use anyhow::{
    Result,
    ensure,
};
use clumsy_runtime::{
    AsyncReadAt,
    Backend,
    IoBuf,
    IoBufMut,
    Runtime,
    buf::ReadBuffers,
    fs::File,
    net::{
        TcpListener,
        TcpStream,
    },
    tagged::{
        Policy,
        TaggedEndpoint,
        Transport,
    },
    time::{
        sleep,
        timeout,
    },
};
use clumsy_tensor::{
    DType,
    Device,
    HostBuffer,
    HostBuffers,
    Tensor,
};
use std::{
    io::Write,
    process::{
        Child,
        Command,
    },
    time::Duration,
};

const SMALL: usize = 4096;
const LARGE: usize = 2 * 1024 * 1024;
const HEADER: u64 = 1;
const ACK: u64 = 2;
const REJECT: u64 = 3;
const ADDRESS: &str = "CLUMSY_REMOTE_TENSOR_SENDER";

// An exact allowlist for a smoke, not a general-purpose tensor wire format.
// Start with a short message and then reuse the same slots for both sizes.
fn cases(amd: bool) -> impl Iterator<Item = (u64, usize)> {
    [(10, SMALL), (11, SMALL), (12, LARGE), (13, SMALL), (14, LARGE)]
        .into_iter()
        .take(if amd { 5 } else { 3 })
}
fn header(tag: u64, bytes: usize) -> String {
    format!("{tag} U8 {} 256 {bytes}", bytes / 256)
}
fn pattern(tag: u64, index: usize) -> u8 {
    (index ^ (index >> 8) ^ (index >> 16) ^ (tag as usize * 17)) as u8
}
async fn open(stream: TcpStream) -> Result<TaggedEndpoint> {
    let ep = TaggedEndpoint::open(stream, Policy::RequireOfi).await?;
    assert_eq!(ep.transport(), Transport::Ofi);
    let info = ep.ofi_info().unwrap();
    eprintln!("pid {}: {info:?}", std::process::id());
    assert_eq!(&*info.provider, "tcp;ofi_rxm");
    assert_eq!(&*info.domain, "lo");
    Ok(ep)
}

#[test]
#[ignore = "internal file peer"]
fn sender() -> Result<()> {
    let Ok(addr) = std::env::var(ADDRESS) else {
        return Ok(());
    };
    let amd = std::env::var_os("CLUMSY_REMOTE_TENSOR_AMD").is_some();
    let path = std::env::temp_dir().join(format!("clumsy-tensor-{}.bin", std::process::id()));
    let mut fixture = std::fs::File::create_new(&path)?;
    Runtime::builder().backend(Backend::Poll).build()?.block_on(async {
        let file = File::open(&path).await?;
        std::fs::remove_file(&path)?;
        let mut slot = ReadBuffers::new(LARGE, 1)?.acquire(LARGE)?;
        let ptr = slot.read_ptr();
        for (tag, len) in cases(amd) {
            for (i, byte) in slot.as_mut_slice()[..len].iter_mut().enumerate() {
                *byte = pattern(tag, i);
            }
            fixture.write_all(&slot.as_slice()[..len])?;
        }
        fixture.sync_all()?;
        drop(fixture);
        slot.as_mut_slice().fill(0);
        timeout(Duration::from_secs(30), async {
            let ep = open(TcpStream::connect(addr).await?).await?;
            let mut offset = 0;
            for (tag, len) in cases(amd) {
                let mut at = 0;
                while at < len {
                    let (result, view) = file.read_at(slot.slice_mut(at..len), offset + at as u64).await;
                    slot = view.into_inner();
                    let n = result?;
                    ensure!(n != 0, "short file");
                    at += n;
                }
                offset += len as u64;
                ep.send_tagged(HEADER, header(tag, len)).await.0?;
                let short = tag == 10;
                let (sent, view) = ep.send_tagged(tag, slot.slice(..len - usize::from(short))).await;
                sent?;
                slot = view.into_inner();
                assert_eq!(ptr, slot.read_ptr());
                ep.recv_tagged(if short { REJECT } else { ACK }, vec![]).await.0?;
            }
            Ok(())
        })
        .await
        .expect("file peer stalled")
    })
}

#[cfg(feature = "hip")]
fn dma_buf(device: &Device, bytes: &[u8], dims: &[usize]) -> Result<Tensor> {
    use clumsy_tensor::{
        DynLayout,
        TensorPool,
    };
    let mut lease = TensorPool::new(0).acquire(bytes.len(), device.as_ref())?;
    let mut export = lease.hip_mut()?.export_dma_buf()?;
    export.write_from_host(bytes)?;
    export.close()?;
    // SAFETY: the synchronized mapping initialized the entire U8 allocation.
    let storage = unsafe { lease.into_storage::<u8>()? };
    Tensor::from_storage(storage, DynLayout::contiguous(dims)?, 0)
}

async fn receive(ep: &TaggedEndpoint, slot: HostBuffer<u8>, tag: u64, len: usize) -> Result<Option<HostBuffer<u8>>> {
    let (n, metadata) = ep.recv_tagged(HEADER, Vec::with_capacity(64)).await;
    assert_eq!(&metadata[..n?], header(tag, len).as_bytes());
    assert!(slot.is_empty());
    let ptr = slot.read_ptr();
    let (n, slot) = ep.recv_tagged(tag, slot).await;
    let n = n?;
    assert_eq!(slot.read_ptr(), ptr);
    assert_eq!(slot.bytes_init(), n);
    Ok((n == len).then_some(slot))
}

struct Peer(Child);
impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn run(device: Device) -> Result<()> {
    let amd = !matches!(device, Device::Cpu);
    let buffers = HostBuffers::new(device.clone(), LARGE, 1)?;
    let page: usize = String::from_utf8(Command::new("getconf").arg("PAGESIZE").output()?.stdout)?
        .trim()
        .parse()?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let mut child = Command::new(std::env::current_exe()?);
    child
        .args(["--exact", "sender", "--ignored", "--nocapture"])
        .env(ADDRESS, listener.local_addr()?.to_string())
        .env_remove("CLUMSY_REMOTE_TENSOR_AMD");
    if amd {
        child.env("CLUMSY_REMOTE_TENSOR_AMD", "1");
    }
    let mut peer = Peer(child.spawn()?);
    timeout(Duration::from_secs(35), async {
        let ep = open(listener.accept().await?.0).await?;
        let mut address = None;
        for (tag, len) in cases(amd) {
            let slot = buffers.acquire::<u8>(len)?;
            assert_eq!(slot.read_ptr() as usize % page, 0);
            assert_eq!(*address.get_or_insert(slot.read_ptr()), slot.read_ptr());
            let received = receive(&ep, slot, tag, len).await?;
            if tag == 10 {
                assert!(received.is_none());
                assert_eq!(buffers.checked_out(), 0);
                ep.send_tagged(REJECT, vec![]).await.0?;
                continue;
            }
            let dims = [len / 256, 256];
            let (path, tensor) = {
                let slot = received.expect("incomplete tensor payload");
                if !amd {
                    ("CPU", Tensor::from_slice(slot.as_ref(), &dims)?)
                } else {
                    #[cfg(feature = "hip")]
                    if tag >= 13 {
                        ("DMA-BUF", dma_buf(&device, slot.as_ref(), &dims)?)
                    } else {
                        ("staged", Tensor::from_host_buffer(slot, &dims).await?)
                    }
                    #[cfg(not(feature = "hip"))]
                    unreachable!()
                }
            };
            assert_eq!(buffers.checked_out(), 0);
            assert_eq!(tensor.dtype(), DType::U8);
            assert!(tensor.layout().dims().eq(dims) && tensor.layout().is_contiguous());
            assert!(tensor.device().same_device(&device.as_ref()));
            let copied = tensor.copy().await?;
            assert!(copied.device().same_device(&device.as_ref()));
            let verify = |bytes: &[u8]| {
                assert_eq!(bytes.len(), len);
                assert!(bytes.iter().enumerate().all(|(i, &x)| x == pattern(tag, i)));
            };
            if amd {
                // The only slot still holds the received payload. Make every
                // stale byte fail verification if readback skips any of it.
                buffers
                    .acquire::<u8>(len)?
                    .writer()
                    .try_extend((0..len).map(|i| !pattern(tag, i)))?;
                verify(copied.to_host_buffer::<u8>(&buffers).await?.as_ref());
            } else {
                verify(&copied.as_slice::<u8>()?);
            }
            eprintln!("{path}: {dims:?} U8, {len} bytes exact, page={page}");
            ep.send_tagged(ACK, vec![]).await.0?;
        }
        #[cfg(feature = "hip")]
        if let Device::Hip(hip) = &device {
            use sha2::{
                Digest,
                Sha256,
            };
            hip.inspect_image(&clumsy_kernels::DATA, |image| {
                let hash = Sha256::digest(image)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                eprintln!("loaded DATA: {} bytes, sha256={hash}", image.len());
            })?;
        }
        // Keep OFI and its control socket open until the sender observes the last ACK.
        loop {
            if let Some(status) = peer.0.try_wait()? {
                ensure!(status.success(), "file peer: {status}");
                return Ok(());
            }
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("receiver stalled")
}

#[test]
#[ignore = "requires tcp;ofi_rxm on lo"]
fn ofi_cpu() -> Result<()> {
    Runtime::builder()
        .backend(Backend::Poll)
        .build()?
        .block_on(run(Device::Cpu))
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires tcp;ofi_rxm on lo, HIP DATA and writable ROCr DMA-BUF export"]
fn ofi_amd() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    Runtime::builder().backend(Backend::Poll).build()?.block_on(run(device))
}
