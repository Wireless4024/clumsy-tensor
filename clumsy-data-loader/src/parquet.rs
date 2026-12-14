//! Projected local Parquet input, enabled by the opt-in `parquet` feature.
//!
//! Only selected leaf columns are decoded. Rows retain their order; tokenization
//! and training objectives belong to callers.
//! Metadata and the decoder's pages, dictionaries and batches still occupy memory:
//! this avoids collecting a corpus, not a fixed byte limit independent of the file.
//! Uncompressed, Snappy and Zstandard data are supported without Arrow.
use ::parquet::basic::{
    ConvertedType,
    LogicalType,
    Repetition,
};
use ::parquet::file::reader::{
    FileReader,
    SerializedFileReader,
};
use ::parquet::record::{
    Field,
    Row,
    reader::RowIter,
};
use ::parquet::schema::types::Type;
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::{
    fs::File,
    path::Path,
    sync::Arc,
};

/// Borrowed fields of one projected row. Copy only the values the resulting
/// owned dataset item needs. Dots traverse non-repeated struct fields.
pub struct ProjectedRow<'a>(&'a Row);

impl ProjectedRow<'_> {
    fn field(&self, path: &str) -> Result<&Field> {
        let mut row = self.0;
        let mut names = path.split('.').peekable();
        while let Some(name) = names.next() {
            let (_, field) = row
                .get_column_iter()
                .find(|(n, _)| n.as_str() == name)
                .with_context(|| format!("field {path:?} not in projection"))?;
            ensure!(!matches!(field, Field::Null), "null field {path:?}");
            if names.peek().is_none() {
                return Ok(field);
            }
            let Field::Group(group) = field else {
                anyhow::bail!("{path:?} is not a struct path")
            };
            row = group;
        }
        anyhow::bail!("empty field path")
    }
    pub fn string(&self, path: &str) -> Result<&str> {
        match self.field(path)? {
            Field::Str(s) => Ok(s),
            _ => anyhow::bail!("expected UTF-8 text at {path:?}"),
        }
    }
    pub fn bytes(&self, path: &str) -> Result<&[u8]> {
        match self.field(path)? {
            Field::Bytes(b) => Ok(b.data()),
            _ => anyhow::bail!("expected binary field at {path:?}"),
        }
    }
    pub fn integer(&self, path: &str) -> Result<i64> {
        Ok(match self.field(path)? {
            Field::Byte(v) => i64::from(*v),
            Field::Short(v) => i64::from(*v),
            Field::Int(v) => i64::from(*v),
            Field::Long(v) => *v,
            Field::UByte(v) => i64::from(*v),
            Field::UShort(v) => i64::from(*v),
            Field::UInt(v) => i64::from(*v),
            Field::ULong(v) => i64::try_from(*v).with_context(|| format!("{path:?} exceeds i64"))?,
            _ => anyhow::bail!("expected integer field at {path:?}"),
        })
    }
}

fn project(group: &Type, paths: &[&[&str]]) -> Result<Type> {
    let mut fields = Vec::new();
    for path in paths {
        ensure!(
            group.get_fields().iter().any(|f| f.name() == path[0]),
            "missing Parquet field {:?}",
            path.join(".")
        );
    }
    for field in group.get_fields() {
        let tails = paths
            .iter()
            .filter(|p| p[0] == field.name())
            .map(|p| &p[1..])
            .collect::<Vec<_>>();
        if tails.is_empty() {
            continue;
        }
        ensure!(
            field.get_basic_info().repetition() != Repetition::REPEATED,
            "repeated Parquet field {:?}",
            field.name()
        );
        if field.is_primitive() {
            ensure!(
                tails.len() == 1 && tails[0].is_empty(),
                "duplicate or invalid leaf {:?}",
                field.name()
            );
            fields.push(field.clone());
        } else {
            ensure!(
                tails.iter().all(|p| !p.is_empty()),
                "select a leaf under {:?}",
                field.name()
            );
            fields.push(Arc::new(project(field, &tails)?));
        }
    }
    Ok(Type::GroupType {
        basic_info: group.get_basic_info().clone(),
        fields,
    })
}

fn open_rows(path: &Path, projection: impl FnOnce(&Type) -> Result<Type>) -> Result<RowIter<'static>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = SerializedFileReader::new(file)?;
    let schema = projection(reader.metadata().file_metadata().schema())
        .with_context(|| format!("projecting {}", path.display()))?;
    Ok(RowIter::from_file_into(Box::new(reader)).project(Some(schema))?)
}

/// Open a lazy ordered dataset by mapping selected primitive leaves to owned
/// items on the file worker. The mapper should extract fields, not decode images
/// or tokenize. `batch_size` bounds rows per worker job, not total bytes.
pub fn read_mapped<T: Send + 'static>(
    path: impl AsRef<Path>,
    columns: &[&str],
    batch_size: usize,
    mut map: impl FnMut(ProjectedRow<'_>) -> Result<T> + Send + 'static,
) -> Result<crate::Dataset<T>> {
    ensure!(
        !columns.is_empty() && columns.iter().all(|s| s.split('.').all(|n| !n.is_empty())),
        "expected nonempty Parquet leaf paths"
    );
    let path = path.as_ref().to_owned();
    let columns: Vec<String> = columns.iter().map(|s| (*s).to_owned()).collect();
    crate::Dataset::from_blocking_iter(
        move || {
            let parts: Vec<Vec<_>> = columns.iter().map(|s| s.split('.').collect()).collect();
            let paths = parts.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let rows = open_rows(&path, |schema| project(schema, &paths))?;
            Ok(rows.enumerate().map(move |(i, row)| {
                row.map_err(anyhow::Error::from)
                    .and_then(|r| map(ProjectedRow(&r)))
                    .with_context(|| format!("{}: Parquet row {}", path.display(), i + 1))
            }))
        },
        batch_size,
    )
}

/// Owned, fallible iterator over one text column of a local file.
///
/// Nulls are errors, not empty strings or silently skipped rows. Missing,
/// non-string, nested and repeated columns fail at open. Reading stops after
/// the first error, including a corrupt page or unsupported compression codec.
pub struct TextReader {
    rows: Option<RowIter<'static>>,
}

impl TextReader {
    /// Read the `text` column, as used by WikiText.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_column(path, "text")
    }

    /// Read a named top-level UTF-8 column without decoding other columns.
    pub fn open_column(path: impl AsRef<Path>, column: &str) -> Result<Self> {
        let path = path.as_ref();
        let rows = open_rows(path, |schema| {
            let projection = project(schema, &[&[column]])?;
            let field = &projection.get_fields()[0];
            let info = field.get_basic_info();
            ensure!(
                field.is_primitive()
                    && info.repetition() != Repetition::REPEATED
                    && (info.logical_type_ref() == Some(&LogicalType::String)
                        || info.converted_type() == ConvertedType::UTF8),
                "{}: column {column:?} must be a non-repeated top-level UTF-8 string",
                path.display()
            );
            Ok(projection)
        })?;
        Ok(Self { rows: Some(rows) })
    }
}

impl Iterator for TextReader {
    type Item = Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        let row = self.rows.as_mut()?.next()?;
        let result = row
            .map_err(anyhow::Error::from)
            .and_then(|row| match row.into_columns().pop() {
                Some((_, Field::Str(text))) => Ok(text),
                Some((name, Field::Null)) => {
                    anyhow::bail!("Parquet text column {name:?} contains null")
                }
                _ => anyhow::bail!("expected a Parquet UTF-8 text value"),
            });
        if result.is_err() {
            self.rows = None;
        }
        Some(result)
    }
}
