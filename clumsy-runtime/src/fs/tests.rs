use super::{
    File,
    OpenOptions,
    StdFile,
};
use crate::{
    AsyncReadAt,
    AsyncWriteAt,
    IoBuf,
    IoBufMut,
    block_on,
};
use futures_util::{
    StreamExt,
    future::join3,
};
use std::{
    io,
    path::{
        Path,
        PathBuf,
    },
    rc::Rc,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

#[cfg(feature = "fastrace")]
#[path = "tests/tracing.rs"]
mod tracing;

#[path = "tests/registered.rs"]
mod registered;

#[cfg(target_os = "linux")]
#[path = "tests/dma_buf.rs"]
mod dma_buf;

struct TestFile(PathBuf);
impl TestFile {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "clumsy-runtime-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir(&directory).unwrap();
        Self(directory)
    }
    fn path(&self) -> PathBuf {
        self.0.join("data")
    }
}
impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct LocalBuf {
    bytes: Vec<u8>,
    owner: Rc<()>,
    owner_thread: std::thread::ThreadId,
}
impl LocalBuf {
    fn assert_owner(&self) {
        assert_eq!(std::thread::current().id(), self.owner_thread);
    }
}
impl Drop for LocalBuf {
    fn drop(&mut self) {
        self.assert_owner();
    }
}
// Vec owns stable storage; the Rc metadata deliberately makes this buffer non-Send.
unsafe impl IoBuf for LocalBuf {
    fn read_ptr(&self) -> *const u8 {
        self.assert_owner();
        self.bytes.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.assert_owner();
        self.bytes.len()
    }
}
unsafe impl IoBufMut for LocalBuf {
    fn write_ptr(&mut self) -> *mut u8 {
        self.assert_owner();
        self.bytes.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.assert_owner();
        self.bytes.capacity()
    }
    unsafe fn set_init(&mut self, n: usize) {
        self.assert_owner();
        unsafe {
            IoBufMut::set_init(&mut self.bytes, n);
        }
    }
}

async fn write_all_at<W: AsyncWriteAt>(writer: &mut W, mut buf: Vec<u8>, offset: u64) {
    let mut written = 0;
    while written < buf.len() {
        let remaining = buf.len() - written;
        let (result, slice) = writer.write_at(buf.slice(written..), offset + written as u64).await;
        let n = result.unwrap();
        assert!(n > 0 && n <= remaining);
        written += n;
        buf = slice.into_inner();
    }
}

async fn read_at<R: AsyncReadAt, B: IoBufMut>(reader: &R, buf: B, offset: u64) -> (usize, B) {
    let (result, buf) = reader.read_at(buf, offset).await;
    (result.unwrap(), buf)
}

async fn conformance(
    open: impl AsyncFn(&Path) -> io::Result<File>,
    create: impl AsyncFn(&Path) -> io::Result<File>,
    open_with: impl AsyncFn(&Path, &OpenOptions) -> io::Result<File>,
) {
    let fixture = TestFile::new();
    let path = fixture.path();
    assert!(open(&path).await.is_err());
    std::fs::write(&path, b"old contents that must be truncated").unwrap();
    let mut reader = open(&path).await.unwrap();
    let default = match &*reader.0 {
        super::Backend::Std(_) => 32,
        super::Backend::Uring(_) => 32,
    };
    assert_eq!(reader.read_concurrency(), default);
    assert_eq!(reader, reader.clone());
    assert_ne!(reader, open(&path).await.unwrap());
    let mut writer = create(&path).await.unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);

    // The blanket implementations work for generic callers borrowing a reader/writer.
    write_all_at(&mut &mut writer, b"abcdEFGH".to_vec(), 0).await;
    write_all_at(&mut writer, b"12".to_vec(), 2).await;
    // Success means the write is complete even before the explicit flush.
    assert_eq!(std::fs::read(&path).unwrap(), b"ab12EFGH");
    writer.flush().await.unwrap();
    let metadata = reader.metadata().await.unwrap();
    assert!(metadata.is_file);
    assert_eq!(metadata.length, 8);
    assert_eq!(metadata.modified, std::fs::metadata(&path).unwrap().modified().ok());

    #[cfg(unix)]
    {
        use std::os::{
            fd::{
                AsRawFd,
                BorrowedFd,
            },
            unix::fs::FileExt,
        };
        let fd = reader.as_raw_fd();
        assert_eq!(reader.as_raw_fd(), fd);
        // reader owns this descriptor throughout the borrow; only the duplicate closes.
        let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
        let external = std::fs::File::from(borrowed.try_clone_to_owned().unwrap());
        let mut bytes = [0; 8];
        assert_eq!(external.read_at(&mut bytes, 0).unwrap(), 8);
        assert_eq!(&bytes, b"ab12EFGH");
    }

    let owner = Rc::new(());
    let buf = LocalBuf {
        bytes: Vec::with_capacity(4),
        owner: owner.clone(),
        owner_thread: std::thread::current().id(),
    };
    let pointer = buf.read_ptr();
    let (n, buf) = read_at(&&mut reader, buf, 4).await;
    assert_eq!(n, 4);
    assert_eq!(buf.bytes, b"EFGH");
    assert_eq!(buf.read_ptr(), pointer);
    assert!(Rc::ptr_eq(&buf.owner, &owner));

    // Owned slices bound the destination and preserve the initialized suffix.
    let (n, slice) = read_at(&reader, buf.slice_mut(1..3), 0).await;
    assert_eq!(n, 2);
    let buf = slice.into_inner();
    assert_eq!(buf.bytes, b"EabH");
    let (n, buf) = read_at(&reader, buf, 4).await;
    assert_eq!(n, 4);
    assert_eq!(buf.bytes, b"EFGH");
    let (n, buf) = read_at(&reader, buf, 8).await;
    assert_eq!(n, 0);
    assert_eq!(buf.bytes, b"EFGH");

    let (n, partial) = read_at(&reader, vec![b'?'; 5].into_boxed_slice(), 6).await;
    assert_eq!(n, 2);
    assert_eq!(&*partial, b"GH???");
    let (n, empty) = read_at(&reader, Vec::with_capacity(4), 100).await;
    assert_eq!(n, 0);
    assert!(empty.is_empty());
    let (n, empty) = read_at(&reader, vec![9].slice_mut(1..1), u64::MAX).await;
    assert_eq!(n, 0);
    assert_eq!(empty.into_inner(), [9]);
    let (result, empty) = writer.write_at(Vec::new(), u64::MAX).await;
    assert_eq!(result.unwrap(), 0);
    assert!(empty.is_empty());

    // Wrong access mode and invalid offsets must still return the original buffer.
    let (result, buf) = writer.read_at(buf, 0).await;
    assert!(result.is_err());
    assert_eq!(buf.read_ptr(), pointer);
    assert_eq!(buf.bytes, b"EFGH");
    let (result, buf) = reader.read_at(buf, u64::MAX).await;
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(buf.read_ptr(), pointer);
    assert_eq!(buf.bytes, b"EFGH");

    let source: Rc<[u8]> = Rc::from(&b"no"[..]);
    let (result, source) = reader.write_at(source, 0).await;
    assert!(result.is_err());
    let pointer = source.read_ptr();
    let (result, source) = writer.write_at(source, u64::MAX).await;
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(source.read_ptr(), pointer);
    assert_eq!(source.as_slice(), b"no");
    assert_eq!(std::fs::read(&path).unwrap(), b"ab12EFGH");

    // Neutral options can read and write without truncating an existing file.
    assert_eq!(
        open_with(&path, &OpenOptions::new()).await.err().unwrap().kind(),
        io::ErrorKind::InvalidInput,
    );
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    let mut file = open_with(&path, &options).await.unwrap();
    let (n, buf) = read_at(&file, Vec::with_capacity(8), 0).await;
    assert_eq!(n, 8);
    assert_eq!(buf, b"ab12EFGH");
    write_all_at(&mut file, b"xy".to_vec(), 2).await;
    assert_eq!(std::fs::read(&path).unwrap(), b"abxyEFGH");
    drop(file);

    // create_new takes precedence over create/truncate and never clobbers a file.
    let mut exclusive = options.clone();
    exclusive.create_new(true).truncate(true);
    assert_eq!(
        open_with(&path, &exclusive).await.err().unwrap().kind(),
        io::ErrorKind::AlreadyExists,
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"abxyEFGH");
    let fresh = fixture.0.join("fresh");
    drop(open_with(&fresh, &exclusive).await.unwrap());
    assert_eq!(std::fs::metadata(&fresh).unwrap().len(), 0);

    let created = fixture.0.join("created");
    drop(open_with(&created, &options).await.unwrap());
    options.create(false).truncate(true);
    drop(open_with(&path, &options).await.unwrap());
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
    assert_eq!(
        open_with(&fixture.0.join("missing"), &options)
            .await
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::NotFound,
    );
    // Metadata and adoption must keep the opened generation after a path replacement.
    std::fs::rename(&path, fixture.0.join("retained")).unwrap();
    std::fs::write(&path, b"replacement").unwrap();
    assert_eq!(reader.metadata().await.unwrap().length, 0);
    assert_eq!(reader.try_clone_std().await.unwrap().metadata().unwrap().len(), 0);
    batch_conformance(open_with).await;
}

async fn batch_conformance(open_with: impl AsyncFn(&Path, &OpenOptions) -> io::Result<File>) {
    let fixture = TestFile::new();
    let path = fixture.path();
    let source = (0..65536).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    std::fs::write(&path, &source).unwrap();
    let mut options = OpenOptions::new();
    options.read(true).read_concurrency(2);
    let file = open_with(&path, &options).await.unwrap();
    assert_eq!(file.read_concurrency(), 2);
    let owner = Rc::new(());
    let offsets = [4096, 0, 32768, 4096, 65534, 65536, u64::MAX];
    let requests: [_; 7] = std::array::from_fn(|i| {
        (
            LocalBuf {
                bytes: vec![b'?'; 4],
                owner: owner.clone(),
                owner_thread: std::thread::current().id(),
            },
            offsets[i],
        )
    });
    let pointers = requests.each_ref().map(|(buf, _)| buf.read_ptr());
    let first = file.read_batch_at(requests).collect::<Vec<_>>();
    let second = file
        .read_batch_at(vec![(vec![0; 3], 9000), (vec![0; 2], 1000)])
        .collect::<Vec<_>>();
    let shared = &file;
    let direct = read_at(&shared, Vec::with_capacity(4), 16000);
    let (first, second, (n, buf)) = join3(first, second, direct).await;
    assert_eq!(n, 4);
    assert_eq!(buf, &source[16000..16004]);
    let mut seen = [false; 7];
    for (index, buf, result) in first {
        assert!(!seen[index]);
        seen[index] = true;
        assert_eq!(buf.read_ptr(), pointers[index]);
        assert!(Rc::ptr_eq(&buf.owner, &owner));
        if offsets[index] == u64::MAX {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
            assert_eq!(buf.bytes, b"????");
        } else {
            let start = offsets[index] as usize;
            let n = result.unwrap();
            assert_eq!(n, 4.min(source.len() - start));
            assert_eq!(&buf.bytes[..n], &source[start..start + n]);
            assert!(buf.bytes[n..].iter().all(|&b| b == b'?'));
        }
    }
    assert!(seen.into_iter().all(|present| present));
    assert_eq!(Rc::strong_count(&owner), 1);
    assert_eq!(second.len(), 2);
    for (index, buf, result) in second {
        let (offset, count) = [(9000, 3), (1000, 2)][index];
        assert_eq!(result.unwrap(), count);
        assert_eq!(buf, &source[offset..offset + count]);
    }
    let mut empty = file.read_batch_at(Vec::<(Vec<u8>, u64)>::new());
    assert!(empty.next().await.is_none());
    assert!(empty.next().await.is_none());
    drop(empty);
    let mut empty_buffer = file.read_batch_at([(Vec::<u8>::new(), u64::MAX)]);
    let (index, buf, result) = empty_buffer.next().await.unwrap();
    assert_eq!(index, 0);
    assert_eq!(result.unwrap(), 0);
    assert!(buf.is_empty());
    drop(empty_buffer);

    let unpolled = file.read_batch_at((0..5).map(|_| {
        (
            LocalBuf {
                bytes: Vec::with_capacity(4),
                owner: owner.clone(),
                owner_thread: std::thread::current().id(),
            },
            0,
        )
    }));
    assert_eq!(Rc::strong_count(&owner), 6);
    drop(unpolled);
    assert_eq!(Rc::strong_count(&owner), 1);

    // Keyed exact reads from different files fill disjoint parts of one allocation.
    let other_path = fixture.0.join("other");
    std::fs::write(&other_path, b"other-data").unwrap();
    let other = open_with(&other_path, &options).await.unwrap();
    let expected = other.metadata().await.unwrap();
    let buffers = crate::buf::ReadBuffers::new(12, 1).unwrap();
    let (left, rest) = buffers.acquire(12).unwrap().split_at(4).unwrap();
    let (middle, right) = rest.split_at(4).unwrap();
    let mut completed = super::read_batch([
        super::ReadRequest::new(0, file.clone(), 9000, left),
        super::ReadRequest::new(1, other.clone(), 1, middle).checked(expected),
        super::ReadRequest::new(2, file.clone(), 65534, right),
    ])
    .collect::<Vec<_>>()
    .await;
    completed.sort_by_key(|result| result.key);
    let mut regions = Vec::new();
    for result in completed {
        if result.key == 2 {
            assert_eq!(result.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            assert_eq!(result.completed_bytes, 2);
        } else {
            result.result.unwrap();
            assert_eq!(result.completed_bytes, 4);
        }
        regions.push(result.buffer);
    }
    let whole = regions
        .into_iter()
        .reduce(|left, right| left.join(right).unwrap())
        .unwrap();
    assert_eq!(&whole.as_bytes()[..4], &source[9000..9004]);
    assert_eq!(&whole.as_bytes()[4..8], b"ther");
    assert_eq!(&whole.as_bytes()[8..], &[source[65534], source[65535], 0, 0]);
    assert_eq!(buffers.stats().checked_out, 1);
    drop(whole);
    assert_eq!(buffers.stats().checked_out, 0);
    let unpolled = super::read_batch([super::ReadRequest::new(
        (),
        file.clone(),
        0,
        buffers.acquire(12).unwrap(),
    )]);
    assert_eq!(buffers.stats().checked_out, 1);
    drop(unpolled);
    assert_eq!(buffers.stats().checked_out, 0);
    std::fs::write(&other_path, b"changed").unwrap();
    let changed = super::ReadRequest::new((), other, 0, vec![0; 4])
        .checked(expected)
        .read()
        .await;
    assert_eq!(changed.result.unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert_eq!(changed.completed_bytes, 0);

    // Invalid capacity must be rejected before create/truncate has side effects.
    options.write(true).truncate(true).create(true).read_concurrency(0);
    assert_eq!(
        open_with(&path, &options).await.err().unwrap().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(std::fs::read(&path).unwrap(), source);
    assert_eq!(
        open_with(&fixture.0.join("missing"), &options)
            .await
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(!fixture.0.join("missing").exists());
}

#[test]
fn std_variant() {
    block_on(conformance(
        async |path| StdFile::open(path).await.map(File::from),
        async |path| StdFile::create(path).await.map(File::from),
        async |path, options| StdFile::open_with(path, options).await.map(File::from),
    ));
}

fn assert_selected(file: &File) {
    assert!(matches!(&*file.0, super::Backend::Uring(_)));
}

#[test]
fn default_owned_runtime_adapter() {
    let future = conformance(
        async |path| {
            let file = File::open(path).await?;
            assert_selected(&file);
            Ok(file)
        },
        async |path| {
            let file = File::create(path).await?;
            assert_selected(&file);
            Ok(file)
        },
        async |path, options| {
            let file = options.open(path).await?;
            assert_selected(&file);
            Ok(file)
        },
    );
    crate::run(future);
}

#[test]
fn forced_worker_fallback_and_runtime_reuse() {
    for backend in [crate::Backend::Auto, crate::Backend::Poll] {
        let mut runtime = crate::Runtime::builder()
            .backend(backend)
            .blocking_workers(1)
            .blocking_capacity(2)
            .build()
            .unwrap();
        for _ in 0..2 {
            runtime.block_on(conformance(
                async |path| File::open(path).await,
                async |path| File::create(path).await,
                async |path, options| options.open(path).await,
            ));
        }
    }
}

#[test]
fn default_open_requires_runtime_before_creating_a_file() {
    use futures_util::FutureExt;
    let fixture = TestFile::new();
    let path = fixture.path();
    let result = File::create(&path).now_or_never().expect("context error is immediate");
    assert!(result.is_err());
    assert!(!path.exists());
}

#[test]
fn worker_fallback_handles_large_transfers_without_moving_local_buffers() {
    let mut runtime = crate::Runtime::builder().backend(crate::Backend::Poll).build().unwrap();
    runtime.block_on(async {
        let fixture = TestFile::new();
        let path = fixture.path();
        let length = crate::blocking_io::TRANSFER_BYTES + 137;
        let expected = (0..length).map(|n| (n % 251) as u8).collect::<Vec<_>>();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .await
            .unwrap();
        write_all_at(&mut file, expected.clone(), 0).await;
        let owner = Rc::new(());
        let buffer = LocalBuf {
            bytes: vec![9; length + 8],
            owner: owner.clone(),
            owner_thread: std::thread::current().id(),
        };
        let pointer = buffer.read_ptr();
        let mut reads = super::read_batch([super::ReadRequest::new(0, file, 0, buffer.slice(..length))]);
        let completion = reads.next().await.unwrap();
        completion.result.unwrap();
        assert_eq!(completion.completed_bytes, length);
        let buffer = completion.buffer.into_inner();
        assert_eq!(buffer.read_ptr(), pointer);
        assert_eq!(&buffer.bytes[..length], &expected);
        assert_eq!(&buffer.bytes[length..], &[9; 8]);
        drop(buffer);
        assert_eq!(Rc::strong_count(&owner), 1);
    });
}

#[cfg(target_os = "linux")]
#[test]
fn automatic_fallback_records_ring_initialization_failure() {
    // The kernel rejects a queue larger than its maximum before creating it.
    // This exercises Auto's error path without changing host security policy.
    let mut runtime = crate::Runtime::builder().io_entries(u32::MAX).build().unwrap();
    assert_eq!(runtime.backend(), crate::Backend::Poll);
    assert!(runtime.fallback_reason().is_some());
    runtime.block_on(conformance(
        async |path| File::open(path).await,
        async |path| File::create(path).await,
        async |path, options| options.open(path).await,
    ));
    assert!(
        crate::Runtime::builder()
            .backend(crate::Backend::IoUring)
            .io_entries(u32::MAX)
            .build()
            .is_err()
    );
}
