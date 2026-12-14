use anyhow::Result;
use clumsy_data_loader::{
    dataset::Dataset,
    lines::{
        Line,
        LineOptions,
        Lines,
    },
};
use clumsy_runtime::{
    Backend,
    Runtime,
    run_blocking,
};
use std::{
    fs::OpenOptions,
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

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fixture(bytes: &[u8]) -> Result<Fixture> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "clumsy-loader-lines-{}-{}.txt",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&path)?;
    let fixture = Fixture(path);
    file.write_all(bytes)?;
    Ok(fixture)
}

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

async fn collect(mut lines: Lines) -> Result<Vec<Line>> {
    let mut output = Vec::new();
    while let Some(line) = lines.next().await {
        output.push(line?);
    }
    Ok(output)
}

#[test]
fn small_reads_preserve_utf8_crlf_blank_lines_and_physical_positions() -> Result<()> {
    let fixture = fixture("\nalpha\r\nλ\nlast\r".as_bytes())?;
    let expected = vec![
        Line {
            bytes: vec![],
            number: 1,
            byte_offset: 0,
        },
        Line {
            bytes: b"alpha".to_vec(),
            number: 2,
            byte_offset: 1,
        },
        Line {
            bytes: "λ".as_bytes().to_vec(),
            number: 3,
            byte_offset: 8,
        },
        Line {
            bytes: b"last\r".to_vec(),
            number: 4,
            byte_offset: 11,
        },
    ];
    runtime().block_on(async {
        for chunk_bytes in [1, 2, 5, 64] {
            let lines = Lines::open(
                &fixture.0,
                LineOptions {
                    chunk_bytes,
                    ..Default::default()
                },
            )
            .await?;
            assert_eq!(collect(lines).await?, expected);
        }
        Ok(())
    })
}

#[test]
fn empty_files_and_terminated_files_do_not_invent_an_extra_line() -> Result<()> {
    for (input, expected) in [(&b""[..], 0), (&b"a\n"[..], 1), (&b"\n\n"[..], 2), (&b"\r\n"[..], 1)] {
        let fixture = fixture(input)?;
        runtime().block_on(async {
            let lines = Lines::open(&fixture.0, LineOptions::default()).await?;
            assert_eq!(collect(lines).await?.len(), expected);
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn oversized_records_fail_with_the_original_line_and_offset_then_stop() -> Result<()> {
    let fixture = fixture(b"ok\n12345\nlater\n")?;
    runtime().block_on(async {
        let mut lines = Lines::open(
            &fixture.0,
            LineOptions {
                chunk_bytes: 2,
                max_record_bytes: 4,
            },
        )
        .await?;
        assert_eq!(lines.next().await.unwrap()?.bytes, b"ok");
        let error = lines.next().await.unwrap().unwrap_err().to_string();
        assert!(error.contains("line 2 at byte 3"), "{error}");
        assert!(error.contains("maximum record size 4"), "{error}");
        assert!(lines.next().await.is_none());
        Ok(())
    })
}

#[test]
fn zero_options_are_rejected_before_file_open() {
    runtime().block_on(async {
        for options in [
            LineOptions {
                chunk_bytes: 0,
                ..Default::default()
            },
            LineOptions {
                max_record_bytes: 0,
                ..Default::default()
            },
        ] {
            let error = Lines::open("missing-lines-fixture", options).await.err().unwrap();
            assert!(error.to_string().contains("nonzero"));
        }
    });
}

#[test]
fn cancelling_next_during_file_admission_preserves_pending_read_and_position() -> Result<()> {
    let fixture = fixture(b"first\nsecond\nlast")?;
    let (release, waiting) = mpsc::channel();
    runtime().block_on(async {
        let lines = Lines::open(
            &fixture.0,
            LineOptions {
                chunk_bytes: 3,
                ..Default::default()
            },
        )
        .await?;
        let mut data = Dataset::from_stream(lines);
        let mut busy = Box::pin(run_blocking(move || {
            waiting.recv_timeout(Duration::from_secs(2)).unwrap();
        }));
        poll_fn(|cx| {
            assert!(busy.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        let mut next = Box::pin(data.next());
        poll_fn(|cx| {
            assert!(next.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(next);
        release.send(()).unwrap();
        busy.await?;
        for (number, offset, text) in [(1, 0, "first"), (2, 6, "second"), (3, 13, "last")] {
            let line = data.next().await.unwrap()?;
            assert_eq!((line.number, line.byte_offset), (number, offset));
            assert_eq!(line.bytes, text.as_bytes());
        }
        assert!(data.next().await.is_none());
        Ok(())
    })
}
