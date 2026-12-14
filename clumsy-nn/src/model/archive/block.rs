//! Immutable archive blocks, version 1. Wire integers are little endian.
//! A header occupies the first page. Whole tensors follow, each zero-padded to a
//! page. Only block zero carries the shared JSON index, after its last tensor.
//! Putting it last makes offsets independent of the encoded size of the offsets.
use super::{
    ArchiveMetadata,
    File,
    HfFp8Config,
    MAX_HEADER,
    Source,
    SourceArchive,
    SourceShard,
    SourceTensor,
    io,
};
use crate::Result;
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::{
    Metadata,
    OpenOptions,
    WriteRequest,
};
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
};

const MAGIC: &[u8; 8] = b"CLMSYB01";
const CHUNK: usize = 1 << 20;

// Byte arrays keep the wire layout independent of native integer alignment.
#[repr(C)]
struct Header {
    magic: [u8; 8],
    ordinal: [u8; 4],
    count: [u8; 4],
    page: [u8; 8],
    payload_end: [u8; 8],
    index_len: [u8; 8],
    archive_id: [u8; 32],
    checksum: [u8; 32],
}
const HEADER: usize = size_of::<Header>();

impl Header {
    fn view(bytes: &mut [u8]) -> &mut Self {
        let bytes = bytes.first_chunk_mut::<HEADER>().expect("complete block header");
        // SAFETY: repr(C), exclusively byte arrays, alignment one, every bit
        // pattern valid. The reference borrows exactly the first HEADER bytes.
        unsafe { &mut *bytes.as_mut_ptr().cast::<Self>() }
    }
}

/// A reserved byte interval of an existing regular file. Both bounds must be
/// aligned to the writer's page size. A writer needs exclusive use of an
/// unoccupied interval with a zero header. It never resizes the containing file.
#[derive(Clone, Copy, Debug)]
pub struct BlockRegion<'a> {
    pub path: &'a Path,
    pub offset: u64,
    pub length: u64,
}
impl<'a> BlockRegion<'a> {
    /// Host page size for reserving new regions. Readers use the stored size,
    /// not the current host's page size. This does not probe device DMA limits.
    pub fn page_size() -> Result<u64> {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn getpagesize() -> std::ffi::c_int;
            }
            // SAFETY: getpagesize takes no arguments and returns the host VM page size.
            let page = u64::try_from(unsafe { getpagesize() })?;
            ensure!(
                page.is_power_of_two() && (HEADER as u64..=CHUNK as u64).contains(&page),
                "unsupported host page size {page}"
            );
            Ok(page)
        }
        #[cfg(not(unix))]
        anyhow::bail!("no host page probe for this platform")
    }

    pub fn new(path: &'a (impl AsRef<Path> + ?Sized), offset: u64, length: u64) -> Self {
        Self {
            path: path.as_ref(),
            offset,
            length,
        }
    }

    fn check_alignment(self, page: u64) -> Result<()> {
        ensure!(
            page.is_power_of_two()
                && page >= HEADER as u64
                && self.offset.is_multiple_of(page)
                && self.length.is_multiple_of(page)
                && self.length >= page,
            "block region must contain whole aligned pages"
        );
        Ok(())
    }

    async fn open(self, write: bool) -> Result<(File, Metadata)> {
        let end = self.offset.checked_add(self.length).context("block region overflow")?;
        ensure!(self.length >= HEADER as u64, "truncated block header");
        let file = OpenOptions::new().read(true).write(write).open(self.path).await?;
        let stat = file.metadata().await?;
        ensure!(
            stat.is_file && end <= stat.length && end <= i64::MAX as u64,
            "block region outside regular file"
        );
        Ok((file, stat))
    }
}

/// Persistent inventory returned by a writer and by [`SourceArchive::block_metadata`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlockMetadata {
    /// Alignment recorded by the writer in every block.
    pub page_size: u64,
    /// Identifies the ordered payloads and index; opening does not rehash payloads.
    pub archive_id: [u8; 32],
    /// Extents to copy, including padding but not unused destination capacity.
    pub block_lengths: Box<[u64]>,
    index: BlockIndex,
}
impl BlockMetadata {
    pub fn metadata(&self) -> &ArchiveMetadata {
        &self.index.metadata
    }

    /// Physical tensors with block-relative offsets. [`SourceArchive::range`]
    /// instead returns checked absolute file ranges.
    pub fn tensors(&self) -> &BTreeMap<Rc<str>, SourceTensor> {
        &self.index.tensors
    }

    /// Input header maps, independent of the output split. Global Clumsy
    /// schemas are collected on the first header.
    pub fn shard_metadata(&self) -> &[BTreeMap<String, String>] {
        &self.index.shard_metadata
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockIndex {
    tensors: BTreeMap<Rc<str>, SourceTensor>,
    index_metadata: BTreeMap<String, serde_json::Value>,
    shard_metadata: Box<[BTreeMap<String, String>]>,
    metadata: ArchiveMetadata,
    hf_fp8: Option<HfFp8Config>,
}

fn padded(bytes: u64, page: u64) -> Result<u64> {
    bytes.checked_next_multiple_of(page).context("block alignment overflow")
}

impl BlockIndex {
    fn from_source(source: &SourceArchive<'_>) -> Result<Self> {
        // A repack keeps the original local maps, not the empty headers of
        // physical output shards. The live first header may have an updated
        // state schema, and adoption can append new sources.
        let mut shard_metadata = vec![source.shards().first().map(|s| s.metadata.clone()).unwrap_or_default()];
        let first_new = if let Some(block) = source.block_metadata() {
            shard_metadata.extend_from_slice(&block.shard_metadata()[1..]);
            block.block_lengths.len()
        } else {
            1
        };
        for shard in source.shards().iter().skip(first_new) {
            let mut local = shard.metadata.clone();
            for key in [crate::STATE_METADATA_KEY, super::MODEL_METADATA_KEY] {
                if let Some(value) = local.remove(key)
                    && let Some(old) = shard_metadata[0].insert(key.into(), value)
                    && old != shard_metadata[0][key]
                {
                    // Compare typed schemas, not their JSON whitespace.
                    if key == crate::STATE_METADATA_KEY {
                        source.inspect_state()?;
                    } else {
                        source.inspect_model()?;
                    }
                }
            }
            shard_metadata.push(local);
        }
        Ok(Self {
            tensors: source.tensors.clone(),
            index_metadata: source.index_metadata.clone(),
            shard_metadata: shard_metadata.into_boxed_slice(),
            metadata: source.metadata.clone(),
            hf_fp8: source.hf_fp8.as_ref().map(|fp8| fp8.config.clone()),
        })
    }

    fn place(&mut self, regions: &[BlockRegion<'_>], page: u64, reserve: u64) -> Result<Box<[u64]>> {
        let count = regions.len();
        ensure!(
            count > 0 && count <= self.tensors.len().max(1),
            "expected one region or at most one per tensor"
        );
        // Balance whole tensors by padded size, independently of the input
        // files. The index and the payload use the same canonical name order.
        let mut ends = vec![page; count];
        let mut order: Vec<_> = self.tensors.values_mut().collect();
        order.sort_by_key(|t| std::cmp::Reverse(t.length));
        for tensor in order {
            let bytes = padded(tensor.length as u64, page)?;
            let (shard, end) = ends
                .iter_mut()
                .enumerate()
                .filter(|(i, end)| {
                    let limit = if *i == 0 {
                        regions[0].length.saturating_sub(reserve)
                    } else {
                        regions[*i].length
                    };
                    end.checked_add(bytes).is_some_and(|n| n <= limit)
                })
                .min_by_key(|(_, end)| **end)
                .context("no block has room for a complete tensor")?;
            tensor.shard = shard;
            *end += bytes;
        }
        ends.fill(page);
        for tensor in self.tensors.values_mut() {
            let end = &mut ends[tensor.shard];
            tensor.offset = *end;
            *end += padded(tensor.length as u64, page)?;
        }
        Ok(ends.into_boxed_slice())
    }

    fn validate(&self, ends: &[u64], page: u64) -> Result<()> {
        ensure!(!self.shard_metadata.is_empty(), "missing source metadata");
        for local in &self.shard_metadata[1..] {
            ensure!(
                !local.contains_key(crate::STATE_METADATA_KEY) && !local.contains_key(super::MODEL_METADATA_KEY),
                "misplaced global schema"
            );
        }
        let mut cursor = vec![page; ends.len()];
        for (name, tensor) in &self.tensors {
            let bits = tensor
                .shape
                .iter()
                .try_fold(tensor.dtype.bitsize(), |n, dim| n.checked_mul(*dim))
                .context("tensor shape overflow")?;
            ensure!(
                bits.is_multiple_of(8) && bits / 8 == tensor.length,
                "invalid tensor byte length: {name}"
            );
            let next = cursor
                .get_mut(tensor.shard)
                .context("tensor references missing block")?;
            ensure!(tensor.offset == *next, "noncanonical block offset for {name}");
            *next = next
                .checked_add(padded(tensor.length as u64, page)?)
                .context("tensor extent overflow")?;
        }
        ensure!(cursor == ends, "block payload extents differ from inventory");
        Ok(())
    }
}

struct Part {
    file: File,
    stat: Metadata,
    base: u64,
    header: Vec<u8>,
}
impl Part {
    async fn open(region: BlockRegion<'_>, write: bool) -> Result<Self> {
        let (file, stat) = region.open(write).await?;
        let mut header = vec![0; HEADER];
        io::read_exact(&file, region.offset, &mut header, HEADER, crate::IoOptions::default()).await?;
        Ok(Self {
            file,
            stat,
            base: region.offset,
            header,
        })
    }

    async fn write(&self, offset: u64, bytes: Vec<u8>) -> Result<Vec<u8>> {
        let done = WriteRequest::new((), self.file.clone(), self.base + offset, bytes)
            .write()
            .await;
        done.result?;
        Ok(done.buffer)
    }

    async fn sync(&self) -> Result<()> {
        let file = self.file.try_clone_std().await?;
        clumsy_runtime::run_blocking(move || file.sync_data()).await??;
        Ok(())
    }

    fn checksum(&self, index: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(&self.header[..std::mem::offset_of!(Header, checksum)])
            .chain_update(index)
            .finalize()
            .into()
    }
}

impl SourceArchive<'_> {
    /// Original persisted inventory, independent of subsequent reader-local
    /// changes (e.g. attaching a configuration document).
    pub fn block_metadata(&self) -> Option<&BlockMetadata> {
        self.block.as_deref()
    }

    /// Stream this physical inventory to one reserved file region. See [`Self::write_blocks`].
    pub async fn write_block(&mut self, destination: BlockRegion<'_>) -> Result<BlockMetadata> {
        self.write_blocks(&[destination]).await
    }

    /// Write one archive into disjoint, exclusively reserved regions. Whole
    /// tensors are balanced across regions; the first also needs space for the
    /// shared index. The index must round-trip through bounded JSON.
    /// No conversion, device allocation or payload-sized staging is performed.
    /// A failed write can leave uncommitted bytes; only a complete set opens.
    pub async fn write_blocks(&mut self, regions: &[BlockRegion<'_>]) -> Result<BlockMetadata> {
        let count = u32::try_from(regions.len())?;
        let page = BlockRegion::page_size()?;
        for region in regions {
            region.check_alignment(page)?;
        }
        let mut inventory = BlockIndex::from_source(self)?;
        let mut lengths = inventory.place(regions, page, page)?;
        let mut index = serde_json::to_vec(&inventory)?;
        // Reserve at least one page up front. For a tight primary region,
        // rebalance with the actual encoded size before writing anything.
        let reserve = padded(index.len() as u64, page)?;
        if reserve > regions[0].length.saturating_sub(lengths[0]) {
            lengths = inventory.place(regions, page, reserve)?;
            index = serde_json::to_vec(&inventory)?;
        }
        let index_len = index.len() as u64;
        ensure!(index_len <= MAX_HEADER, "block index exceeds metadata bound");
        // Exercise the reader's depth bound and logical schema checks before
        // copying any payload or publishing a block it could not reopen.
        let BlockIndex { metadata, .. } = serde_json::from_slice(&index).context("invalid block index")?;
        self.resolve_metadata(metadata)?;
        let index_offset = lengths[0];
        inventory.validate(&lengths, page)?;
        lengths[0] = index_offset
            .checked_add(padded(index_len, page)?)
            .context("block size overflow")?;
        let mut parts = Vec::with_capacity(regions.len());
        for (region, &size) in regions.iter().zip(&lengths) {
            ensure!(size <= region.length, "insufficient block capacity including index");
            let part = Part::open(*region, true).await?;
            ensure!(part.header.iter().all(|&b| b == 0), "block header is already occupied");
            parts.push(part);
        }
        check_disjoint(parts.iter().zip(regions.iter().map(|r| r.length)), &self.sources).await?;
        self.check_generation().await?;
        let mut id = Sha256::new()
            .chain_update(page.to_le_bytes())
            .chain_update(count.to_le_bytes())
            .chain_update(&index);
        let mut buffer = Vec::new();
        for (name, tensor) in &inventory.tensors {
            let range = self.range(name)?;
            for start in (0..tensor.length).step_by(CHUNK) {
                let n = CHUNK.min(tensor.length - start);
                buffer.resize(padded(n as u64, page)? as usize, 0);
                self.read_owned_range(&range.subrange(start..start + n)?, &mut buffer)
                    .await?;
                id.update(&buffer[..n]);
                buffer[n..].fill(0);
                buffer = parts[tensor.shard].write(tensor.offset + start as u64, buffer).await?;
            }
        }
        self.check_generation().await?;
        let archive_id: [u8; 32] = id.finalize().into();
        index.resize(usize::try_from(padded(index_len, page)?)?, 0);
        index = parts[0].write(index_offset, index).await?;
        index.truncate(index_len as usize);
        // Publish the index owner last. A short header write is detected by the
        // checksum; stale headers cannot authorize a partially overwritten body.
        for (ordinal, part) in parts.iter_mut().enumerate().rev() {
            part.sync().await?;
            let (end, bytes) = if ordinal == 0 {
                (index_offset, index.as_slice())
            } else {
                (lengths[ordinal], &[][..])
            };
            *Header::view(&mut part.header) = Header {
                magic: *MAGIC,
                ordinal: (ordinal as u32).to_le_bytes(),
                count: count.to_le_bytes(),
                page: page.to_le_bytes(),
                payload_end: end.to_le_bytes(),
                index_len: (bytes.len() as u64).to_le_bytes(),
                archive_id,
                checksum: [0; 32],
            };
            let checksum = part.checksum(bytes);
            Header::view(&mut part.header).checksum = checksum;
            part.header.resize(page as usize, 0);
            let header = std::mem::take(&mut part.header);
            part.write(0, header).await?;
            part.sync().await?;
        }
        Ok(BlockMetadata {
            page_size: page,
            archive_id,
            block_lengths: lengths,
            index: inventory,
        })
    }
}

// Compare open files, not paths: hard links must not hide a collision. Writers
// own the full reservations; relocated readers need only the occupied extents.
async fn check_disjoint<'a>(
    parts: impl ExactSizeIterator<Item = (&'a Part, u64)>,
    inputs: &[Source<'_>],
) -> Result<()> {
    #[cfg(unix)]
    async fn identity(file: &File) -> Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let file = file.try_clone_std().await?;
        let stat = clumsy_runtime::run_blocking(move || file.metadata()).await??;
        Ok((stat.dev(), stat.ino()))
    }
    // Without a native file ID, conservatively reject indistinguishable
    // generations rather than trusting two different path spellings.
    #[cfg(not(unix))]
    async fn identity(file: &File) -> Result<(u64, Option<std::time::SystemTime>)> {
        let stat = file.metadata().await?;
        Ok((stat.length, stat.modified))
    }
    let mut ranges = Vec::with_capacity(parts.len());
    for (part, length) in parts {
        let key = identity(&part.file).await?;
        ranges.push((key, part.base, part.base + length));
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0 || pair[0].2 <= pair[1].1,
            "overlapping archive blocks"
        );
    }
    for input in inputs {
        if let Source::File { file, .. } = input {
            let id = identity(file).await?;
            ensure!(!ranges.iter().any(|r| r.0 == id), "output aliases an archive input");
        }
    }
    Ok(())
}

impl SourceArchive<'static> {
    /// Open a single self-contained block, without scanning tensor bytes.
    pub async fn open_block(region: BlockRegion<'_>) -> Result<Self> {
        Self::open_blocks(&[region]).await
    }

    /// Reassemble a complete set in any order. Occupied extents in the same
    /// file must be disjoint. Only caller-supplied regions are opened; neither
    /// the index nor the headers can select another path.
    pub async fn open_blocks(regions: &[BlockRegion<'_>]) -> Result<Self> {
        ensure!(!regions.is_empty(), "missing archive blocks");
        let mut parts = BTreeMap::new();
        let mut ends = vec![0; regions.len()];
        let mut index = Vec::new();
        let mut id = None;
        for &region in regions {
            let mut part = Part::open(region, false).await?;
            let header = Header::view(&mut part.header);
            ensure!(&header.magic == MAGIC, "unpublished or unsupported archive block");
            let ordinal = u32::from_le_bytes(header.ordinal) as usize;
            let count = u32::from_le_bytes(header.count) as usize;
            ensure!(count == regions.len() && ordinal < count, "incomplete block set");
            ensure!(!parts.contains_key(&ordinal), "duplicate block ordinal");
            let page = u64::from_le_bytes(header.page);
            region.check_alignment(page)?;
            let end = u64::from_le_bytes(header.payload_end);
            let size = u64::from_le_bytes(header.index_len);
            let identity = (header.archive_id, page);
            let checksum = header.checksum;
            ensure!(
                *id.get_or_insert(identity) == identity,
                "mismatched block IDs or alignment"
            );
            ensure!(
                size <= MAX_HEADER && (size != 0) == (ordinal == 0),
                "invalid block index length"
            );
            ensure!(
                end >= page
                    && end.is_multiple_of(page)
                    && end <= region.length
                    && padded(size, page)? <= region.length - end,
                "block extent outside supplied region"
            );
            let bytes = if ordinal == 0 {
                index.resize(usize::try_from(size)?, 0);
                io::read_exact(
                    &part.file,
                    region.offset + end,
                    &mut index,
                    size as usize,
                    crate::IoOptions::default(),
                )
                .await?;
                index.as_slice()
            } else {
                &[]
            };
            ensure!(part.checksum(bytes) == checksum, "incomplete or corrupt block metadata");
            ends[ordinal] = end;
            parts.insert(ordinal, part);
        }
        let metadata: BlockIndex = serde_json::from_slice(&index).context("parse block index")?;
        // The writer emits ordered maps. Reject duplicate keys rather than
        // letting a last-wins JSON decoder silently replace a tensor.
        ensure!(serde_json::to_vec(&metadata)? == index, "noncanonical block index");
        let (archive_id, page_size) = id.context("missing archive ID")?;
        metadata.validate(&ends, page_size)?;
        ends[0] += padded(index.len() as u64, page_size)?;
        if parts.len() > 1 {
            check_disjoint(parts.values().zip(ends.iter().copied()), &[]).await?;
        }
        let mut archive = Self::empty();
        archive.stats.index_bytes = index.len() as u64;
        archive.stats.header_bytes = (HEADER * regions.len()) as u64;
        archive.index_metadata = metadata.index_metadata.clone();
        archive.tensors = metadata.tensors.clone();
        for t in archive.tensors.values_mut() {
            // The complete padded interval was validated against this region.
            t.offset += parts[&t.shard].base;
        }
        for (i, part) in parts {
            archive.shards.push(SourceShard {
                name: format!("<block:{i}>"),
                length: part.stat.length,
                header_bytes: HEADER as u64,
                metadata: if i == 0 {
                    metadata.shard_metadata[0].clone()
                } else {
                    BTreeMap::new()
                },
            });
            archive.sources.push(Source::File {
                file: part.file,
                length: part.stat.length,
                modified: part.stat.modified,
                failed: false,
            });
        }
        archive.check_generation().await?;
        archive.metadata = archive.resolve_metadata(metadata.metadata.clone())?;
        if let Some(config) = &metadata.hf_fp8 {
            archive = archive.with_hf_fp8(config)?;
        }
        archive.block = Some(Rc::new(BlockMetadata {
            archive_id,
            page_size,
            block_lengths: ends.into_boxed_slice(),
            index: metadata,
        }));
        Ok(archive)
    }
}
