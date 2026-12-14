use super::{
    File,
    OpenOptions,
    StdFile,
    TestFile,
};
use crate::{
    Backend,
    Runtime,
    buf::{
        DmaBuf,
        ReadBuffers,
    },
    fs::RegisteredBuffers,
};
use std::{
    cell::Cell,
    io,
    os::unix::net::UnixStream,
    rc::Rc,
};

fn rejected_export(releases: &Rc<Cell<usize>>) -> io::Result<DmaBuf> {
    let (socket, _) = UnixStream::pair()?;
    let releases = releases.clone();
    // SAFETY: a socket cannot be a DMA-BUF or map any memory. Only exercise
    // rejection paths and the exporter's responsibility for closing its FD.
    unsafe {
        DmaBuf::from_export(socket.into(), 4096, 4096, move |fd| {
            drop(fd);
            releases.set(releases.get() + 1);
            Ok(())
        })
    }
}

#[test]
fn no_implicit_staging_or_flag_changes() -> io::Result<()> {
    let fixture = TestFile::new();
    let path = fixture.path();
    std::fs::write(&path, b"data")?;
    let releases = Rc::new(Cell::new(0));
    Runtime::builder().backend(Backend::Poll).build()?.block_on(async {
        let file = File::open(&path).await?;
        let standard = File::from(StdFile::open(&path).await?);
        for (file, kind) in [
            (file, io::ErrorKind::InvalidInput),
            (standard, io::ErrorKind::Unsupported),
        ] {
            let failure = file.register_dma_buf(rejected_export(&releases)?).err().unwrap();
            assert_eq!(failure.kind(), kind);
        }
        assert_eq!(releases.get(), 2);
        Ok(())
    })
}

#[test]
#[ignore = "requires native io_uring, fixed buffers and an O_DIRECT-capable filesystem"]
fn rejected_dma_buf_does_not_displace_host_registrations() -> io::Result<()> {
    let fixture = TestFile::new();
    let path = fixture.path();
    std::fs::write(&path, [9u8; 4096])?;
    Runtime::builder().backend(Backend::IoUring).build()?.block_on(async {
        let pool = ReadBuffers::new(4096, 1)?;
        let host = RegisteredBuffers::new(pool.allocations());
        let releases = Rc::new(Cell::new(0));
        let file = OpenOptions::new().read(true).direct(true).open(&path).await?;
        let failure = file.register_dma_buf(rejected_export(&releases)?).err().unwrap();
        assert!(failure.raw_os_error().is_some(), "{failure}");
        assert_eq!(releases.get(), 1);
        let stats = host.registration_stats().unwrap();
        assert_eq!((stats.failures, stats.active_regions, stats.active_bytes), (1, 1, 4096));
        let read = crate::fs::ReadRequest::new((), file, 0, pool.acquire(4096)?)
            .registered(&host, crate::fs::FixedIo::Require)
            .read()
            .await;
        read.result?;
        assert_eq!(read.io.fixed.reads, 1);
        assert_eq!(read.buffer.as_bytes(), &[9; 4096]);
        Ok(())
    })
}
