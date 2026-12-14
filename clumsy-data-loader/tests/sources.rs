use anyhow::Result;
use clumsy_data_loader::{
    Dataset,
    DatasetSource,
    SourceFormat,
    TrainingRecord,
    lines::LineOptions,
};
use clumsy_runtime::{
    Backend,
    Runtime,
};
use std::{
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fixture(extension: &str, bytes: &[u8]) -> Result<Fixture> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "clumsy-loader-source-{}-{}.{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
        extension
    ));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&path)?;
    let fixture = Fixture(path);
    file.write_all(bytes)?;
    Ok(fixture)
}

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(2)
        .build()
        .unwrap()
}

async fn collect(mut data: Dataset<TrainingRecord>) -> Result<Vec<TrainingRecord>> {
    let mut records = Vec::new();
    while let Some(record) = data.next().await {
        records.push(record?);
    }
    Ok(records)
}

#[test]
fn inferred_text_sources_preserve_physical_lines_including_blank_records() -> Result<()> {
    for extension in ["txt", "text"] {
        let file = fixture(extension, " first \r\n\nλ".as_bytes())?;
        runtime().block_on(async {
            let data = Dataset::load(&file.0).await?;
            assert_eq!(
                collect(data).await?,
                [
                    TrainingRecord::text(" first "),
                    TrainingRecord::text(""),
                    TrainingRecord::text("λ")
                ]
            );
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn invalid_text_keeps_standard_error_bytes_and_physical_context() -> Result<()> {
    let file = fixture("txt", b"first\n\xe2\x82\nnever\n")?;
    runtime().block_on(async {
        let mut data = Dataset::load(&file.0).await?;
        assert_eq!(data.next().await.unwrap()?, TrainingRecord::text("first"));
        let error = data.next().await.unwrap().unwrap_err();
        let utf8 = error
            .downcast_ref::<std::string::FromUtf8Error>()
            .expect("standard owned UTF-8 error");
        assert_eq!(utf8.as_bytes(), &[0xe2, 0x82]);
        assert_eq!(utf8.utf8_error().valid_up_to(), 0);
        assert_eq!(utf8.utf8_error().error_len(), None);
        let message = format!("{error:#}");
        assert!(message.contains("text line 2 (byte 6)"), "{message}");
        assert!(message.contains(file.0.to_str().unwrap()), "{message}");
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn reopening_a_source_starts_from_its_first_record() -> Result<()> {
    let file = fixture("text", b"first\n\nlast")?;
    let source = DatasetSource::new(&file.0)
        .line_options(LineOptions {
            chunk_bytes: 2,
            ..Default::default()
        })
        .decode_batch_size(2);
    runtime().block_on(async {
        let mut first = source.open().await?;
        assert_eq!(first.next().await.unwrap()?, TrainingRecord::text("first"));
        drop(first);
        let expected = vec![
            TrainingRecord::text("first"),
            TrainingRecord::text(""),
            TrainingRecord::text("last"),
        ];
        assert_eq!(collect(source.open().await?).await?, expected);
        assert_eq!(collect(source.open().await?).await?, expected);
        Ok(())
    })
}

#[test]
fn explicit_formats_override_the_filename_extension() -> Result<()> {
    let json = fixture("txt", b"{\"text\":\"decoded\"}\n")?;
    let plain = fixture("jsonl", b"plain text\n\n")?;
    runtime().block_on(async {
        let json = DatasetSource::new(&json.0).format(SourceFormat::Jsonl);
        assert_eq!(collect(json.open().await?).await?, [TrainingRecord::text("decoded")]);
        let plain = DatasetSource::new(&plain.0).format(SourceFormat::Text);
        assert_eq!(
            collect(plain.open().await?).await?,
            [TrainingRecord::text("plain text"), TrainingRecord::text("")]
        );
        Ok(())
    })
}

#[test]
fn jsonl_and_ndjson_inference_skip_blank_lines_and_preserve_record_families() -> Result<()> {
    let input = concat!(
        "\n \t\r\n",
        "{\"text\":\"one\",\"source\":\"fixture\"}\r\n",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"},",
        "{\"role\":\"assistant\",\"content\":\"answer\"}]}\n",
        "{\"prompt\":\"p\",\"completion\":\"c\"}"
    );
    for extension in ["jsonl", "ndjson"] {
        let file = fixture(extension, input.as_bytes())?;
        runtime().block_on(async {
            let source = DatasetSource::new(&file.0)
                .line_options(LineOptions {
                    chunk_bytes: 3,
                    ..Default::default()
                })
                .decode_batch_size(2);
            let records = collect(source.open().await?).await?;
            assert_eq!(records.len(), 3);
            assert_eq!(records[0].as_text(), Some("one"));
            assert_eq!(records[0].extensions()["source"], "fixture");
            assert_eq!(records[1].as_chat().unwrap().messages.len(), 2);
            assert_eq!(records[2].as_prompt_completion(), Some(("p", "c")));
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn a_jsonl_failure_keeps_its_physical_line_and_is_terminal() -> Result<()> {
    let file = fixture("jsonl", b"{\"text\":\"first\"}\n\n{bad}\n{\"text\":\"never\"}\n")?;
    runtime().block_on(async {
        let mut data = DatasetSource::new(&file.0).decode_batch_size(2).open().await?;
        assert_eq!(data.next().await.unwrap()?, TrainingRecord::text("first"));
        let error = data.next().await.unwrap().unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("line 3"), "{message}");
        assert!(message.contains(file.0.to_str().unwrap()), "{message}");
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn source_options_enforce_line_and_decode_limits() -> Result<()> {
    let file = fixture("txt", b"12345\n")?;
    runtime().block_on(async {
        let mut data = DatasetSource::new(&file.0)
            .line_options(LineOptions {
                chunk_bytes: 2,
                max_record_bytes: 4,
            })
            .open()
            .await?;
        assert!(
            data.next()
                .await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("maximum record size 4")
        );
        assert!(data.next().await.is_none());
        assert!(DatasetSource::new(&file.0).decode_batch_size(0).open().await.is_err());
        Ok(())
    })
}

#[cfg(not(feature = "parquet"))]
#[test]
fn parquet_without_the_feature_returns_an_actionable_error() -> Result<()> {
    let file = fixture("parquet", b"")?;
    runtime().block_on(async {
        let error = match Dataset::load(&file.0).await {
            Err(error) => error,
            Ok(mut data) => data
                .next()
                .await
                .expect("disabled format must report an error")
                .unwrap_err(),
        };
        let message = format!("{error:#}");
        assert!(message.contains("parquet"), "{message}");
        assert!(message.contains("feature"), "{message}");
        Ok(())
    })
}

#[cfg(feature = "parquet")]
mod parquet_sources {
    use super::*;
    use clumsy_data_loader::parquet::TextReader;
    use parquet::{
        basic::Compression,
        data_type::{
            ByteArray,
            ByteArrayType,
            Int64Type,
        },
        file::{
            properties::WriterProperties,
            writer::SerializedFileWriter,
        },
        schema::parser::parse_message_type,
    };
    use std::sync::Arc;

    fn parquet_fixture(compression: Compression) -> Result<Fixture> {
        let fixture = fixture("parquet", b"")?;
        let file = OpenOptions::new().write(true).truncate(true).open(&fixture.0)?;
        let schema = Arc::new(parse_message_type(
            "message dataset { REQUIRED INT64 id; OPTIONAL BINARY text (UTF8); OPTIONAL BINARY content (UTF8); }",
        )?);
        let properties = Arc::new(WriterProperties::builder().set_compression(compression).build());
        let mut writer = SerializedFileWriter::new(file, schema, properties)?;
        for (ids, texts, levels, content) in [
            ([1, 2], vec![" first\n", ""], [1, 1], ["custom one", ""]),
            ([3, 4], vec!["λ text \n"], [1, 0], ["custom three", "custom four"]),
        ] {
            let mut group = writer.next_row_group()?;
            let mut column = group.next_column()?.unwrap();
            column.typed::<Int64Type>().write_batch(&ids, None, None)?;
            column.close()?;
            let mut column = group.next_column()?.unwrap();
            let texts = texts.into_iter().map(ByteArray::from).collect::<Vec<_>>();
            column
                .typed::<ByteArrayType>()
                .write_batch(&texts, Some(&levels), None)?;
            column.close()?;
            let mut column = group.next_column()?.unwrap();
            let content = content.into_iter().map(ByteArray::from).collect::<Vec<_>>();
            column
                .typed::<ByteArrayType>()
                .write_batch(&content, Some(&[1, 1]), None)?;
            column.close()?;
            group.close()?;
        }
        writer.close()?;
        Ok(fixture)
    }

    #[test]
    fn asynchronous_parquet_matches_the_projected_reader_and_stops_on_null() -> Result<()> {
        for compression in [
            Compression::UNCOMPRESSED,
            Compression::SNAPPY,
            Compression::ZSTD(Default::default()),
        ] {
            let file = parquet_fixture(compression)?;
            let expected = TextReader::open(&file.0)?.take(3).collect::<Result<Vec<_>>>()?;
            runtime().block_on(async {
                for batch_size in [1, 3, 8] {
                    let mut data = DatasetSource::new(&file.0).decode_batch_size(batch_size).open().await?;
                    for text in &expected {
                        assert_eq!(data.next().await.unwrap()?.as_text(), Some(text.as_str()));
                    }
                    let error = data.next().await.unwrap().unwrap_err();
                    assert!(format!("{error:#}").contains("null"));
                    assert!(data.next().await.is_none());
                }
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn parquet_custom_columns_preserve_all_rows_and_reopen_independently() -> Result<()> {
        let file = parquet_fixture(Compression::SNAPPY)?;
        let source = DatasetSource::new(&file.0)
            .format(SourceFormat::Parquet)
            .text_column("content")
            .decode_batch_size(2);
        runtime().block_on(async {
            let expected = ["custom one", "", "custom three", "custom four"]
                .into_iter()
                .map(TrainingRecord::text)
                .collect::<Vec<_>>();
            assert_eq!(collect(source.open().await?).await?, expected);
            assert_eq!(collect(source.open().await?).await?, expected);
            Ok(())
        })
    }

    #[test]
    fn parquet_missing_and_nontext_columns_fail_without_yielding_rows() -> Result<()> {
        let file = parquet_fixture(Compression::SNAPPY)?;
        runtime().block_on(async {
            for (column, expected) in [("missing", "missing"), ("id", "UTF-8")] {
                let source = DatasetSource::new(&file.0).text_column(column);
                let error = match source.open().await {
                    Err(error) => error,
                    Ok(mut data) => {
                        let error = data.next().await.expect("bad schema must fail").unwrap_err();
                        assert!(data.next().await.is_none());
                        error
                    }
                };
                let message = format!("{error:#}");
                assert!(message.contains(expected), "{message}");
            }
            Ok(())
        })
    }
}
