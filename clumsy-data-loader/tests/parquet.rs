#![cfg(feature = "parquet")]
use anyhow::Result;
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
use std::{
    fs::{
        File,
        OpenOptions,
    },
    path::PathBuf,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
};

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn fixture() -> Result<Fixture> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "clumsy-data-loader-parquet-{}-{}.parquet",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let file: File = OpenOptions::new().write(true).create_new(true).open(&path)?;
    let fixture = Fixture(path);
    let schema = Arc::new(parse_message_type(
        "message dataset { REQUIRED INT64 id; OPTIONAL BINARY text (UTF8); REQUIRED GROUP image { REQUIRED BINARY bytes; REQUIRED BINARY path (UTF8); } }",
    )?);
    let properties = Arc::new(WriterProperties::builder().set_compression(Compression::SNAPPY).build());
    let mut writer = SerializedFileWriter::new(file, schema, properties)?;
    for (values, levels) in [(vec![" first\n", ""], vec![1, 1]), (vec!["λ text \n"], vec![1, 0])] {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        column.typed::<Int64Type>().write_batch(&[1, 2], None, None)?;
        column.close()?;
        let mut column = group.next_column()?.unwrap();
        let values = values.into_iter().map(ByteArray::from).collect::<Vec<_>>();
        column
            .typed::<ByteArrayType>()
            .write_batch(&values, Some(&levels), None)?;
        column.close()?;
        for values in [[&[0xff][..], &[0x00][..]], [b"a".as_slice(), b"b".as_slice()]] {
            let bytes = values
                .into_iter()
                .map(|v| ByteArray::from(v.to_vec()))
                .collect::<Vec<_>>();
            let mut column = group.next_column()?.unwrap();
            column.typed::<ByteArrayType>().write_batch(&bytes, None, None)?;
            column.close()?;
        }
        group.close()?;
    }
    writer.close()?;
    Ok(fixture)
}

#[test]
fn projected_text_preserves_rows_across_groups_and_stops_on_null() -> Result<()> {
    let fixture = fixture()?;
    let mut rows = TextReader::open(&fixture.0)?;
    assert_eq!(rows.next().unwrap()?, " first\n");
    assert_eq!(rows.next().unwrap()?, "");
    assert_eq!(rows.next().unwrap()?, "λ text \n");
    assert!(rows.next().unwrap().unwrap_err().to_string().contains("null"));
    assert!(rows.next().is_none());
    Ok(())
}

#[test]
fn missing_and_nontext_columns_fail_at_open() -> Result<()> {
    let fixture = fixture()?;
    assert!(TextReader::open_column(&fixture.0, "missing").is_err());
    assert!(TextReader::open_column(&fixture.0, "id").is_err());
    Ok(())
}

#[test]
fn mapped_nested_fields_preserve_bytes_order_and_row_errors() -> Result<()> {
    use clumsy_data_loader::parquet::read_mapped;
    let file = fixture()?;
    clumsy_runtime::block_on(async {
        let mut rows = read_mapped(&file.0, &["image.bytes", "id", "text"], 3, |r| {
            assert!(r.string("image.path").is_err()); // sibling not projected
            Ok((
                r.integer("id")?,
                r.bytes("image.bytes")?.to_vec(),
                r.string("text")?.to_owned(),
            ))
        })?;
        for (id, bytes, text) in [(1, 255, " first\n"), (2, 0, ""), (1, 255, "λ text \n")] {
            assert_eq!(rows.next().await.unwrap()?, (id, vec![bytes], text.to_owned()));
        }
        let error = rows.next().await.unwrap().unwrap_err();
        assert!(format!("{error:#}").contains("Parquet row 4"));
        assert!(format!("{error:#}").contains("null field"));
        assert!(rows.next().await.is_none());
        Ok(())
    })
}

#[test]
#[ignore = "requires WIKITEXT_DIR clone and WIKITEXT_TEXT_DIR containing matching first-100-row text inputs"]
fn local_wikitext_matches_text_inputs() -> Result<()> {
    let dataset = PathBuf::from(std::env::var("WIKITEXT_DIR")?);
    let text = PathBuf::from(std::env::var("WIKITEXT_TEXT_DIR")?);
    for split in ["train", "validation"] {
        let path = dataset
            .join("wikitext-2-raw-v1")
            .join(format!("{split}-00000-of-00001.parquet"));
        let rows = TextReader::open(&path)?.take(100).collect::<Result<Vec<_>>>()?;
        assert_eq!(rows.len(), 100);
        assert_eq!(
            rows.concat(),
            std::fs::read_to_string(text.join(format!("{split}.txt")))?
        );
    }
    Ok(())
}
