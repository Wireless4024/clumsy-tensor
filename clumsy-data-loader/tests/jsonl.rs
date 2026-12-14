use anyhow::{
    Context as _,
    Result,
};
use clumsy_data_loader::{
    ChatExample,
    ChatMessage,
    Dataset,
    Role,
    TrainingRecord,
    jsonl::{
        self,
        JsonlOptions,
    },
    lines::LineOptions,
};
use clumsy_runtime::{
    Backend,
    Runtime,
};
use serde::{
    Deserialize,
    Serialize,
};
use simd_json::prelude::*;
use std::{
    cell::Cell,
    fs::{
        self,
        OpenOptions,
    },
    io::Write,
    path::PathBuf,
    rc::Rc,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-loader-jsonl-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> Result<PathBuf> {
        let path = self.path(name);
        let mut file = OpenOptions::new().create_new(true).write(true).open(&path)?;
        file.write_all(bytes)?;
        Ok(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

async fn collect<T: 'static>(mut data: Dataset<T>) -> Result<Vec<T>> {
    let mut rows = Vec::new();
    while let Some(row) = data.next().await {
        rows.push(row?);
    }
    Ok(rows)
}

#[derive(Debug)]
struct RayonDecoded {
    index: usize,
    text: String,
}

impl<'de> Deserialize<'de> for RayonDecoded {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        if rayon::current_thread_index().is_none() {
            return Err(serde::de::Error::custom("JSONL decoding did not run on Rayon"));
        }
        #[derive(Deserialize)]
        struct Wire {
            index: usize,
            text: String,
        }
        let value = Wire::deserialize(deserializer)?;
        Ok(Self {
            index: value.index,
            text: value.text,
        })
    }
}

#[test]
fn jsonl_parallelism_uses_rayon_and_preserves_record_order() -> Result<()> {
    let fixture = Fixture::new()?;
    let expected = (0..17).map(|index| "λ".repeat(index + 1)).collect::<Vec<_>>();
    let input = expected
        .iter()
        .enumerate()
        .map(|(index, text)| format!("{{\"index\":{index},\"text\":\"{text}\"}}\n"))
        .collect::<String>();
    let path = fixture.write("parallel.jsonl", input.as_bytes())?;
    // The local runtime occupies one Rayon thread; two remain for CPU jobs.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
    pool.install(|| {
        runtime().block_on(async {
            for parse_parallelism in [1, 2, 4] {
                let rows = jsonl::read_with_options::<RayonDecoded>(
                    &path,
                    JsonlOptions {
                        parse_parallelism,
                        lines: LineOptions {
                            chunk_bytes: 11,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .await?;
                let rows = collect(rows).await?;
                assert_eq!(rows.len(), expected.len());
                for (index, row) in rows.into_iter().enumerate() {
                    assert_eq!(row.index, index);
                    assert_eq!(row.text, expected[index]);
                }
            }
            Ok(())
        })
    })
}

#[test]
fn zero_jsonl_parallelism_is_rejected_before_opening_a_file() -> Result<()> {
    assert_eq!(JsonlOptions::default().parse_parallelism, 2);
    let fixture = Fixture::new()?;
    runtime().block_on(async {
        let result = jsonl::read_with_options::<TrainingRecord>(
            fixture.path("does-not-exist.jsonl"),
            JsonlOptions {
                parse_parallelism: 0,
                ..Default::default()
            },
        )
        .await;
        let error = match result {
            Ok(_) => panic!("zero parse parallelism must be rejected"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("parse parallelism must be nonzero"),
            "{error:#}"
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires a usable native io_uring backend; run explicitly for native file qualification"]
fn native_io_uring_roundtrip_preserves_owned_records_across_small_reads() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("native.jsonl");
    let records = vec![
        TrainingRecord::text("Unicode λ and an embedded\nnewline"),
        TrainingRecord::prompt_completion("Question:", " answer"),
    ];
    let expected = records.clone();
    let mut runtime = Runtime::builder().backend(Backend::IoUring).build()?;
    runtime.block_on(async {
        assert_eq!(
            Dataset::from_iter(records.into_iter().map(Ok))
                .write_jsonl(&path)
                .await?,
            2
        );
        let data = jsonl::read_with_options::<TrainingRecord>(
            &path,
            JsonlOptions {
                lines: LineOptions {
                    chunk_bytes: 3,
                    max_record_bytes: 1024,
                },
                skip_blank_lines: true,
                ..Default::default()
            },
        )
        .await?
        .prefetch(1)?;
        assert_eq!(collect(data).await?, expected);
        Ok(())
    })
}

#[test]
fn fallback_short_writes_preserve_a_record_larger_than_one_transfer() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("large.jsonl");
    // The polling file adapter caps each worker transfer at 1 MiB. This record
    // must take multiple writes, including a split inside UTF-8 JSON content.
    let record = TrainingRecord::text("λ".repeat(600_000));
    let expected = record.clone();
    runtime().block_on(async {
        assert_eq!(Dataset::from_iter([Ok(record)]).write_jsonl(&path).await?, 1);
        let rows = collect(Dataset::load(&path).await?).await?;
        assert_eq!(rows, [expected]);
        Ok::<_, anyhow::Error>(())
    })?;
    assert!(fs::metadata(path)?.len() > 1024 * 1024);
    Ok(())
}

#[test]
fn typed_records_cross_tiny_reads_skip_blanks_and_keep_final_unterminated_record() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.write(
        "training.jsonl",
        concat!(
            " \t\r\n",
            "{\"text\":\"  λ\\n\"}\r\n",
            "\n",
            "{\"prompt\":\"question\",\"completion\":\" answer\"}\n",
            "\t \n",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello\",\"weight\":1}]}"
        )
        .as_bytes(),
    )?;
    let expected = vec![
        TrainingRecord::text("  λ\n"),
        TrainingRecord::prompt_completion("question", " answer"),
        TrainingRecord::conversation(ChatExample::new(vec![
            ChatMessage::new(Role::User, "hi"),
            ChatMessage::new(Role::Assistant, "hello").with_weight(1)?,
        ])),
    ];
    runtime().block_on(async {
        for chunk_bytes in [1, 2, 7, 64] {
            let rows = jsonl::read_with_options::<TrainingRecord>(
                &path,
                JsonlOptions {
                    lines: LineOptions {
                        chunk_bytes,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await?;
            assert_eq!(collect(rows).await?, expected);
        }
        Ok(())
    })
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct CustomRow {
    key: String,
    values: Vec<u32>,
}

#[test]
fn generic_jsonl_accepts_a_custom_owned_schema() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.write(
        "custom.jsonl",
        "{\"key\":\"first λ\",\"values\":[1,2]}\n{\"key\":\"second\",\"values\":[]}\n".as_bytes(),
    )?;
    let expected = vec![
        CustomRow {
            key: "first λ".into(),
            values: vec![1, 2],
        },
        CustomRow {
            key: "second".into(),
            values: vec![],
        },
    ];
    runtime().block_on(async {
        assert_eq!(collect(Dataset::<CustomRow>::jsonl(&path).await?).await?, expected);
        let mut typed = jsonl::read::<TrainingRecord>(&path).await?;
        assert!(typed.next().await.unwrap().is_err());
        assert!(typed.next().await.is_none());
        Ok(())
    })
}

#[test]
fn malformed_nonblank_rows_report_physical_context_and_stop() -> Result<()> {
    let fixture = Fixture::new()?;
    let prefix = " \t\r\n{\"text\":\"ok\"}\r\n\n\t \n";
    for (name, bad, expected_detail) in [
        ("syntax.jsonl", "{\"text\":}", None),
        ("schema.jsonl", "{\"text\":7}", Some("$.text")),
    ] {
        let path = fixture.write(
            name,
            format!("{prefix}{bad}\n{{\"text\":\"must not appear\"}}\n").as_bytes(),
        )?;
        runtime().block_on(async {
            for chunk_bytes in [1, 3, 17] {
                let mut data = jsonl::read_with_options::<TrainingRecord>(
                    &path,
                    JsonlOptions {
                        lines: LineOptions {
                            chunk_bytes,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .await?;
                assert_eq!(data.next().await.unwrap()?.as_text(), Some("ok"));
                let error = data.next().await.unwrap().unwrap_err();
                let context = format!("{error:#}");
                assert!(context.contains(&path.display().to_string()), "{context}");
                assert!(
                    context.contains(&format!("JSONL line 5 (byte {})", prefix.len())),
                    "{context}"
                );
                if let Some(detail) = expected_detail {
                    assert!(context.contains(detail), "{context}");
                }
                assert!(data.next().await.is_none());
                assert!(data.next().await.is_none());
            }
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn strict_blank_policy_rejects_whitespace_instead_of_skipping_it() -> Result<()> {
    let fixture = Fixture::new()?;
    let first = "{\"text\":\"first\"}\n";
    let path = fixture.write(
        "strict.jsonl",
        format!("{first} \t\r\n{{\"text\":\"later\"}}\n").as_bytes(),
    )?;
    runtime().block_on(async {
        let mut data = jsonl::read_with_options::<TrainingRecord>(
            &path,
            JsonlOptions {
                lines: LineOptions {
                    chunk_bytes: 1,
                    ..Default::default()
                },
                skip_blank_lines: false,
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(data.next().await.unwrap()?.as_text(), Some("first"));
        let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
        assert!(
            error.contains(&format!("JSONL line 2 (byte {})", first.len())),
            "{error}"
        );
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn only_json_whitespace_is_skipped() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.write("not-blank.jsonl", b" \t\r\n\x0b\n{\"text\":\"later\"}\n")?;
    runtime().block_on(async {
        let mut data = jsonl::read::<TrainingRecord>(&path).await?;
        let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
        assert!(error.contains("JSONL line 2 (byte 4)"), "{error}");
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn maximum_record_override_accepts_boundary_then_rejects_excess() -> Result<()> {
    assert_eq!(JsonlOptions::default().lines.max_record_bytes, 8 * 1024 * 1024);
    let fixture = Fixture::new()?;
    let boundary = "{\"text\":\"ok\"}";
    let path = fixture.write(
        "limited.jsonl",
        format!("{boundary}\n{{\"text\":\"longer\"}}\n").as_bytes(),
    )?;
    runtime().block_on(async {
        let mut data = jsonl::read_with_options::<TrainingRecord>(
            &path,
            JsonlOptions {
                lines: LineOptions {
                    chunk_bytes: 2,
                    max_record_bytes: boundary.len(),
                },
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(data.next().await.unwrap()?.as_text(), Some("ok"));
        let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(
            error.contains(&format!("line 2 at byte {}", boundary.len() + 1)),
            "{error}"
        );
        assert!(
            error.contains(&format!("maximum record size {}", boundary.len())),
            "{error}"
        );
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn invalid_utf8_is_an_error_with_the_original_row_location() -> Result<()> {
    let fixture = Fixture::new()?;
    let prefix = b"\n{\"text\":\"ok\"}\n";
    let mut bytes = prefix.to_vec();
    bytes.extend_from_slice(b"{\"text\":\"");
    bytes.push(0xff);
    bytes.extend_from_slice(b"\"}\n{\"text\":\"later\"}\n");
    let path = fixture.write("invalid-utf8.jsonl", &bytes)?;
    runtime().block_on(async {
        let mut data = jsonl::read_with_options::<TrainingRecord>(
            &path,
            JsonlOptions {
                lines: LineOptions {
                    chunk_bytes: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(data.next().await.unwrap()?.as_text(), Some("ok"));
        let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(
            error.contains(&format!("JSONL line 3 (byte {})", prefix.len())),
            "{error}"
        );
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn export_roundtrip_counts_records_and_escapes_embedded_newlines() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("roundtrip.jsonl");
    let expected = vec![
        TrainingRecord::text("first\nλ"),
        TrainingRecord::prompt_completion("question\r\n", "answer"),
        TrainingRecord::conversation(ChatExample::new(vec![
            ChatMessage::new(Role::User, "hi"),
            ChatMessage::new(Role::Assistant, "hello").with_weight(1)?,
        ])),
    ];
    runtime().block_on(async {
        let count = Dataset::from_iter(expected.clone().into_iter().map(Ok))
            .write_jsonl(&path)
            .await?;
        assert_eq!(count, 3);
        let bytes = fs::read(&path)?;
        assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 3);
        assert_eq!(bytes.last(), Some(&b'\n'));
        assert_eq!(collect(Dataset::<TrainingRecord>::jsonl(&path).await?).await?, expected);

        let empty = fixture.path("empty.jsonl");
        assert_eq!(Dataset::<TrainingRecord>::from_iter([]).write_jsonl(&empty).await?, 0);
        assert!(fs::read(empty)?.is_empty());
        Ok(())
    })
}

#[test]
fn export_never_overwrites_an_existing_file_or_pulls_its_input() -> Result<()> {
    let fixture = Fixture::new()?;
    let original = b"existing file bytes must remain unchanged\n";
    let path = fixture.write("existing.jsonl", original)?;
    let pulls = Rc::new(Cell::new(0));
    let source_pulls = pulls.clone();
    let source = [Ok(TrainingRecord::text("replacement"))]
        .into_iter()
        .inspect(move |_| source_pulls.set(source_pulls.get() + 1));
    runtime().block_on(async {
        let error = Dataset::from_iter(source).write_jsonl(&path).await.unwrap_err();
        assert!(format!("{error:#}").contains("creating new JSONL file"));
        assert_eq!(pulls.get(), 0);
        assert_eq!(fs::read(&path)?, original);
        Ok(())
    })
}

#[test]
fn source_error_leaves_completed_records_and_never_consumes_later_rows() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("partial.jsonl");
    let pulls = Rc::new(Cell::new(0));
    let source_pulls = pulls.clone();
    let first = TrainingRecord::text("complete first record");
    let source = [
        Ok(first.clone()),
        Err(anyhow::anyhow!("source rejected the second record")),
        Ok(TrainingRecord::text("must not be consumed")),
    ]
    .into_iter()
    .inspect(move |_| source_pulls.set(source_pulls.get() + 1));
    runtime().block_on(async {
        let error = Dataset::from_iter(source).write_jsonl(&path).await.unwrap_err();
        let context = format!("{error:#}");
        assert!(context.contains(&path.display().to_string()), "{context}");
        assert!(context.contains("record 2"), "{context}");
        assert!(context.contains("source rejected the second record"), "{context}");
        assert_eq!(pulls.get(), 2);
        let bytes = fs::read(&path)?;
        assert_eq!(bytes.last(), Some(&b'\n'));
        assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1);
        assert_eq!(collect(jsonl::read::<TrainingRecord>(&path).await?).await?, [first]);
        Ok(())
    })
}

#[test]
fn raw_typed_projection_borrows_plain_and_escaped_strings_from_each_input() -> Result<()> {
    #[derive(Deserialize)]
    struct Fields<'a> {
        prompt: &'a str,
        completion: &'a str,
    }
    let fixture = Fixture::new()?;
    let rows = [
        (
            r#"{"prompt":"plain","completion":"answer","unused":{"large":"discard me"}}"#,
            ("plain", "answer"),
        ),
        (
            r#"{"prompt":"hello\n\u03bb","completion":"quote: \" and \ud83d\ude00","unused":[1,2,3]}"#,
            ("hello\nλ", "quote: \" and 😀"),
        ),
    ];
    let mut bytes = b"\n".to_vec();
    let mut expected = Vec::new();
    for index in 0..20 {
        let (json, (prompt, completion)) = rows[index % rows.len()];
        expected.push((
            index as u64 + 2,
            bytes.len() as u64,
            prompt.to_owned(),
            completion.to_owned(),
        ));
        bytes.extend_from_slice(json.as_bytes());
        if index != 19 {
            bytes.extend_from_slice(b"\r\n");
        }
    }
    let path = fixture.write("raw-projection.jsonl", &bytes)?;
    for parallelism in [1, 2, 4] {
        let output = runtime().block_on(async {
            let data = jsonl::read_raw_with_options(
                &path,
                JsonlOptions {
                    parse_parallelism: parallelism,
                    lines: LineOptions {
                        chunk_bytes: 3,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                |raw| {
                    assert!(rayon::current_thread_index().is_some());
                    let start = raw.as_bytes().as_ptr().addr();
                    let end = start + raw.as_bytes().len();
                    let number = raw.line_number();
                    let offset = raw.byte_offset();
                    let record: Fields<'_> = raw.deserialize()?;
                    for field in [record.prompt, record.completion] {
                        assert!(field.as_ptr().addr() >= start);
                        assert!(
                            field.as_ptr().addr() + field.len() <= end,
                            "decoded string must borrow the original mutable line buffer"
                        );
                    }
                    Ok((number, offset, record.prompt.to_owned(), record.completion.to_owned()))
                },
            )
            .await?;
            collect(data).await
        })?;
        // These selected owned fields survive the dataset and runtime.
        assert_eq!(output, expected);
    }
    assert_eq!(fs::read(path)?, bytes);
    Ok(())
}

#[test]
fn raw_dynamic_value_can_be_transformed_and_explicitly_retained() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.write("raw-value.jsonl", br#"{"text":"hello\nworld","extra":7}"#)?;
    let retained = runtime().block_on(async {
        let data = jsonl::read_raw(&path, |raw| {
            let start = raw.as_bytes().as_ptr().addr();
            let end = start + raw.as_bytes().len();
            let mut value = raw.value()?;
            let text = value["text"].as_str().context("expected text")?;
            assert!(text.as_ptr().addr() >= start && text.as_ptr().addr() + text.len() <= end);
            value["text"] = text.to_uppercase().into();
            Ok(value.into_static())
        })
        .await?;
        collect(data).await
    })?;
    assert_eq!(retained[0]["text"].as_str(), Some("HELLO\nWORLD"));
    assert_eq!(retained[0]["extra"].as_u64(), Some(7));
    Ok(())
}

#[test]
fn raw_projection_errors_keep_file_position_and_stop_the_stream() -> Result<()> {
    let fixture = Fixture::new()?;
    let prefix = "{\"text\":\"ok\"}\n\n";
    let path = fixture.write(
        "raw-error.jsonl",
        format!("{prefix}{{\"text\":\"reject\"}}\n{{\"text\":\"later\"}}\n").as_bytes(),
    )?;
    runtime().block_on(async {
        let mut data = jsonl::read_raw(&path, |raw| {
            let value = raw.value()?;
            let text = value["text"].as_str().context("expected text")?;
            anyhow::ensure!(text != "reject", "projection rejected this row");
            Ok(text.to_owned())
        })
        .await?;
        assert_eq!(data.next().await.unwrap()?, "ok");
        let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(error.contains(&format!("line 3 (byte {})", prefix.len())), "{error}");
        assert!(error.contains("projection rejected this row"), "{error}");
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn raw_value_rejects_malformed_json_utf8_and_unpaired_surrogates() -> Result<()> {
    let fixture = Fixture::new()?;
    for (index, invalid) in [b"{broken}".as_slice(), b"{\"text\":\"\xff\"}", br#"{"text":"\ud800"}"#]
        .into_iter()
        .enumerate()
    {
        let mut bytes = b"{}\n".to_vec();
        bytes.extend_from_slice(invalid);
        bytes.extend_from_slice(b"\n{}\n");
        let path = fixture.write(&format!("raw-invalid-{index}.jsonl"), &bytes)?;
        runtime().block_on(async {
            let mut data = jsonl::read_raw(path, |raw| {
                raw.value()?;
                Ok(())
            })
            .await?;
            data.next().await.unwrap()?;
            let error = format!("{:#}", data.next().await.unwrap().unwrap_err());
            assert!(error.contains("line 2 (byte 3)"), "{error}");
            assert!(data.next().await.is_none());
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}
