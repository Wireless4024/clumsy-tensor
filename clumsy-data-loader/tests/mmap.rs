use anyhow::Result;
use clumsy_data_loader::mmap::{
    MmapLineParser,
    MmapLines,
};
use clumsy_runtime::{
    Backend,
    Runtime,
    run_blocking,
    time::timeout,
};
use std::{
    fs::{
        self,
        OpenOptions,
    },
    future::{
        Future,
        poll_fn,
    },
    io::Write,
    path::PathBuf,
    sync::{
        atomic::{
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    task::Poll,
    time::Duration,
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(bytes: &[u8]) -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-mmap-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?
            .write_all(bytes)?;
        Ok(Self(path))
    }
    fn lines(&self) -> Result<MmapLines> {
        // SAFETY: test fixtures are never written after construction; their
        // parsers and jobs finish before the fixture is removed.
        unsafe { MmapLines::new(&self.0) }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn text(line: &str) -> Result<Option<String>> {
    Ok(Some(line.to_owned()))
}

#[test]
fn serial_and_parallel_keep_physical_line_contents() -> Result<()> {
    let fixture = Fixture::new("  first \r\n\nλ\nlast\r".as_bytes())?;
    let parser = fixture.lines()?.make_parser(text);
    let expected = vec!["  first ", "", "λ", "last\r"];
    assert_eq!(parser.clone().collect::<Result<Vec<_>>>()?, expected);
    for parallelism in [1, 2, 3, 16, usize::MAX] {
        let mut output = vec!["existing".to_owned()];
        parser.collect_parallel(parallelism, &mut output)?;
        assert_eq!(&output[1..], expected);
    }
    Ok(())
}

#[test]
fn unsplittable_empty_and_exhausted_inputs_finish_without_replaying() -> Result<()> {
    for bytes in [b"".as_slice(), b"one", b"one\n", b"\n", b"a\nb\nc\nd"] {
        let fixture = Fixture::new(bytes)?;
        let mut parser = fixture.lines()?.make_parser(text);
        let serial = parser.clone().collect::<Result<Vec<_>>>()?;
        for parallelism in [1, 2, 7, usize::MAX] {
            let mut output = Vec::new();
            parser.collect_parallel(parallelism, &mut output)?;
            assert_eq!(output, serial);
            assert!(parser.partitions(parallelism)?.len() <= serial.len());
        }
        parser.skip_lines(serial.len());
        let mut output = Vec::new();
        parser.collect_parallel(4, &mut output)?;
        assert!(output.is_empty());
        assert!(parser.next().is_none());
    }
    let fixture = Fixture::new(b"a\nb\nc\nd")?;
    let mut parser = fixture.lines()?.make_parser(text);
    parser.skip_lines(2);
    let mut output = Vec::new();
    parser.collect_parallel(8, &mut output)?;
    assert_eq!(output, ["c", "d"]);
    parser.reset();
    assert_eq!(parser.next().unwrap()?, "a");
    assert!(parser.partitions(0).is_err());
    Ok(())
}

#[test]
fn partition_reset_stays_in_its_region_and_half_split_uses_unread_input() -> Result<()> {
    let fixture = Fixture::new(b"a\nb\nc\nd\ne\nf\n")?;
    let mut lines = fixture.lines()?;
    lines.skip(2);
    let (left, right) = lines.clone().split_half();
    let mut joined = left.make_parser(text).collect::<Result<Vec<_>>>()?;
    if let Some(right) = right {
        joined.extend(right.make_parser(text).collect::<Result<Vec<_>>>()?);
    }
    assert_eq!(joined, ["c", "d", "e", "f"]);
    for mut part in lines.make_parser(text).partitions(3)? {
        let expected = part.clone().collect::<Result<Vec<_>>>()?;
        assert!(part.next().is_some());
        part.reset();
        assert_eq!(part.collect::<Result<Vec<_>>>()?, expected);
    }
    Ok(())
}

#[test]
fn utf8_and_parser_errors_keep_original_locations_and_are_terminal() -> Result<()> {
    let fixture = Fixture::new(b"first\n\xff\nlater\n")?;
    let mut parser = fixture.lines()?.make_parser(text);
    assert_eq!(parser.next().unwrap()?, "first");
    let error = parser.next().unwrap().unwrap_err();
    let utf8 = error
        .downcast_ref::<std::str::Utf8Error>()
        .expect("standard UTF-8 error");
    assert_eq!(utf8.valid_up_to(), 0);
    assert_eq!(utf8.error_len(), Some(1));
    let message = format!("{error:#}");
    assert!(message.contains("line 2 (byte 6)"), "{message}");
    assert!(parser.next().is_none());
    assert!(parser.partitions(2)?.is_empty());

    let fixture = Fixture::new(b"1\nfirst failure\n3\nsecond failure\n")?;
    let parser = fixture.lines()?.make_parser(|line| Ok(Some(line.parse::<u32>()?)));
    let mut output = vec![99];
    let error = format!("{:#}", parser.collect_parallel(4, &mut output).unwrap_err());
    assert!(error.contains("line 2 (byte 2)"), "{error}");
    assert_eq!(output, [99], "failed full collection must not append a partial result");
    Ok(())
}

#[test]
fn json_parsing_uses_owned_mutable_scratch_without_modifying_the_mapping() -> Result<()> {
    let bytes = b"{\"text\":\"a\\nb\"}\n\n{\"text\":\"second\"}\n";
    let fixture = Fixture::new(bytes)?;
    let mut scratch = Vec::new();
    // Each cloned parser owns its mutable input; mapped bytes remain read-only.
    let parser = fixture.lines()?.make_parser(move |line: &str| {
        if line.is_empty() {
            return Ok(None);
        }
        scratch.clear();
        scratch.extend_from_slice(line.as_bytes());
        Ok(Some(simd_json::serde::from_slice::<serde_json::Value>(&mut scratch)?))
    });
    let mut output = Vec::new();
    parser.collect_parallel(3, &mut output)?;
    assert_eq!(
        output,
        [serde_json::json!({"text":"a\nb"}), serde_json::json!({"text":"second"})]
    );
    assert_eq!(fs::read(&fixture.0)?, bytes);
    Ok(())
}

#[test]
fn async_collection_finishes_while_the_file_worker_and_its_permit_are_occupied() -> Result<()> {
    let fixture = Fixture::new(b"1\n2\n3\n4\n")?;
    // SAFETY: the fixture remains immutable and outlives the awaited parser job.
    let parser = unsafe { MmapLineParser::new(&fixture.0, |line| Ok(Some(line.parse::<u32>()?))) }?;
    let (release, waiting) = mpsc::channel();
    let (started, observed) = mpsc::channel();
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()?
        .block_on(async {
            let mut blocked = Box::pin(run_blocking(move || {
                started.send(()).unwrap();
                waiting.recv_timeout(Duration::from_secs(5)).unwrap();
            }));
            poll_fn(|cx| {
                assert!(blocked.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            observed.recv_timeout(Duration::from_secs(5))?;
            let output = timeout(Duration::from_secs(2), parser.clone().collect_parallel_async(3)).await??;
            assert_eq!(output, [1, 2, 3, 4]);
            let output = timeout(Duration::from_secs(2), parser.collect_parallel_auto_async()).await??;
            assert_eq!(output, [1, 2, 3, 4]);
            release.send(())?;
            blocked.await?;
            Ok(())
        })
}

#[test]
fn exact_line_boundaries_use_the_available_partitions() -> Result<()> {
    let fixture = Fixture::new(b"a\nb\n")?;
    let lines = fixture.lines()?;
    assert_eq!(lines.partition(2)?.len(), 2);
    let (left, right) = lines.split_half();
    assert_eq!(left.make_parser(text).collect::<Result<Vec<_>>>()?, ["a"]);
    assert_eq!(
        right
            .expect("aligned midpoint must split")
            .make_parser(text)
            .collect::<Result<Vec<_>>>()?,
        ["b"]
    );

    let fixture = Fixture::new(b"a\nb\nc\nd\ne\nf\ng\nh\n")?;
    assert_eq!(fixture.lines()?.partition(8)?.len(), 8);
    Ok(())
}

#[test]
fn automatic_partition_budget_uses_floor_division_and_the_cpu_cap() -> Result<()> {
    let cpu_limit = std::thread::available_parallelism().map_or(1, |count| count.get());
    for (len, budget) in [
        (0, 0),
        (65_535, 1),
        (65_536, 1),
        (131_071, 1),
        (131_072, 2),
        (262_144, 4),
    ] {
        let fixture = Fixture::new(&vec![b'\n'; len])?;
        let partitions = fixture.lines()?.partition_auto()?;
        assert_eq!(partitions.len(), budget.min(cpu_limit), "input length {len}");
        let line_count: usize = partitions
            .into_iter()
            .map(|mut part| {
                let mut count = 0;
                while part.next_line_raw().is_some() {
                    count += 1;
                }
                count
            })
            .sum();
        assert_eq!(line_count, len);
    }

    let fixture = Fixture::new(&vec![b'x'; 131_072])?;
    assert_eq!(fixture.lines()?.partition_auto()?.len(), 1, "a long line remains whole");
    let fixture = Fixture::new(b"a\nb\n")?;
    let lines = fixture.lines()?;
    assert_eq!(lines.partition_auto()?.len(), 1);
    assert_eq!(lines.partition(2)?.len(), 2, "explicit parallelism remains an override");
    Ok(())
}

#[test]
fn automatic_collection_uses_the_unread_suffix_in_file_order() -> Result<()> {
    let mut bytes = Vec::with_capacity(32 * 8192);
    for number in 0..32 {
        bytes.extend_from_slice(format!("{number:02}").as_bytes());
        bytes.resize(bytes.len() + 8189, b' ');
        bytes.push(b'\n');
    }
    let fixture = Fixture::new(&bytes)?;
    let mut lines = fixture.lines()?;
    lines.skip(20);
    assert_eq!(lines.partition_auto()?.len(), 1, "only 96 KiB remains unread");
    let parser = lines.make_parser(|line| Ok(Some(line.trim().parse::<u32>()?)));
    let mut output = vec![99];
    parser.collect_parallel_auto(&mut output)?;
    assert_eq!(output, std::iter::once(99).chain(20..32).collect::<Vec<_>>());
    let output = Runtime::builder()
        .backend(Backend::Poll)
        .build()?
        .block_on(parser.collect_parallel_auto_async())?;
    assert_eq!(output, (20..32).collect::<Vec<_>>());

    lines.skip(12);
    assert!(lines.partition_auto()?.is_empty());
    let parser = lines.make_parser(text);
    let mut output = vec!["existing".to_owned()];
    parser.collect_parallel_auto(&mut output)?;
    assert_eq!(output, ["existing"]);
    Ok(())
}
