//! Physical allocation plans over canonical source weights. Groups retain their
//! execution identity; only complete tensors share a block and eviction lifetime.
use super::{
    Entry,
    Group,
    Residency,
    WeightBlocks,
    cache::{
        HostWeight,
        Replica,
    },
};
use crate::{
    DType,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::StorageFormat;
use std::borrow::Cow;

const ALIGNMENT: usize = 16;
#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub block: usize,
    pub offset: usize,
}
pub(super) struct Block {
    pub owner: usize,
    pub members: Vec<usize>,
    pub bytes: usize,
    pub used: usize,
    pub packed: bool,
    pub replica: Replica,
    pub host: Option<HostWeight>,
    pub host_age: u64,
}
impl Block {
    pub fn format(&self, entries: &[Entry]) -> StorageFormat {
        if self.packed {
            StorageFormat::Dense(DType::U8)
        } else {
            let info = &entries[self.members[0]].info;
            info.encoding
                .map_or(StorageFormat::Dense(info.dtype), StorageFormat::Encoded)
        }
    }
    pub fn shape<'a>(&self, entries: &'a [Entry]) -> Cow<'a, [usize]> {
        if self.packed {
            Cow::Owned(vec![self.used])
        } else {
            Cow::Borrowed(&entries[self.members[0]].info.shape)
        }
    }
    pub fn tensor(&self, entry: &Entry, offset: usize) -> Result<Tensor> {
        let tensor = self.replica.tensor.as_ref().context("weight block is not ready")?;
        if !self.packed {
            return Ok(tensor.clone());
        }
        // Both import paths validate each complete representation before the raw
        // block becomes ready. Region publication freezes all writable aliases.
        let value =
            unsafe { tensor.storage_region(offset..offset + entry.source.len(), format(entry), &entry.info.shape)? };
        if entry.info.encoding.is_some() {
            value.with_dequant_dtype(entry.info.dtype)
        } else {
            Ok(value)
        }
    }
}
pub(super) fn format(entry: &Entry) -> StorageFormat {
    entry
        .info
        .encoding
        .map_or(StorageFormat::Dense(entry.info.dtype), StorageFormat::Encoded)
}
fn aligned(bytes: usize, alignment: usize) -> Result<usize> {
    Ok(bytes
        .checked_add(alignment - 1)
        .context("packed weight offset overflow")?
        & !(alignment - 1))
}
fn alignment(entry: &Entry) -> usize {
    ALIGNMENT.max(format(entry).storage_alignment())
}
fn class(value: Residency) -> usize {
    match value {
        Residency::Resident => 0,
        Residency::Deferred => 1,
        Residency::Streamed => 2,
    }
}
fn packable(entry: &Entry, capacity: usize) -> bool {
    !entry.source.is_empty() && entry.source.len() <= capacity
}
/// Plain archive construction can bound compact allocation overhead before
/// declarations. Each leading row may become a separate logical region, needing
/// at most alignment-1 padding bytes. Physical descriptors do not require logical
/// dtype support until requested; unused entries only make the bound conservative.
pub(super) fn source_budget(source: &crate::SourceArchive<'_>, packed: bool) -> Result<u64> {
    source.tensors().iter().try_fold(0u64, |total, (name, value)| {
        let overhead = if let Some(weight) = source.hf_fp8_weight(name) {
            let physical = weight
                .source
                .ranges()
                .try_fold(0usize, |n, r| n.checked_add(r.len()))
                .context("FP8 physical extent overflow")?;
            weight
                .source
                .len()
                .checked_sub(physical)
                .context("FP8 native extent mismatch")? as u64
        } else {
            0
        };
        let padding = if packed && value.length != 0 {
            let alignment = ALIGNMENT.max(value.dtype.bitsize().div_ceil(8));
            (value.shape.first().copied().unwrap_or(1) as u64)
                .checked_mul((alignment - 1) as u64)
                .context("source packing extent overflow")?
        } else {
            0
        };
        total
            .checked_add(value.length as u64)
            .and_then(|n| n.checked_add(padding))
            .and_then(|n| n.checked_add(overhead))
            .context("source weight extent overflow")
    })
}
/// Declaration order supplies locality; file names do not define execution order.
/// Protected and streamed weights never share a block. Canonical aliases retain
/// one slot per owner. A group fitting one normal block is not split merely to
/// fill a preceding tail; larger groups may span blocks without splitting tensors.
pub(super) fn plan(
    entries: &mut [Entry],
    groups: &mut [Group],
    owners: usize,
    packing: Option<WeightBlocks>,
) -> Result<Vec<Block>> {
    let capacity = packing.map(WeightBlocks::capacity).transpose()?;
    if capacity.is_some() {
        ensure!(
            cfg!(target_endian = "little"),
            "packed source weights require native little-endian representation"
        );
    }
    for entry in entries.iter_mut() {
        entry.slots = vec![None; owners];
    }
    for group in groups.iter_mut() {
        group.blocks.clear();
    }
    let mut classes = vec![vec![None; entries.len()]; owners];
    for group in groups.iter() {
        for &entry in &group.members {
            let value = class(group.residency);
            let old = &mut classes[group.owner][entry];
            *old = Some(old.map_or(value, |previous: usize| previous.min(value)));
        }
    }
    let mut blocks: Vec<Block> = Vec::new();
    for owner in 0..owners {
        for kind in 0..3 {
            let mut current: Option<usize> = None;
            for group in groups.iter().filter(|group| group.owner == owner) {
                let mut members = group
                    .members
                    .iter()
                    .copied()
                    .filter(|&entry| classes[owner][entry] == Some(kind) && entries[entry].slots[owner].is_none())
                    .collect::<Vec<_>>();
                if capacity.is_some() {
                    members.sort_unstable();
                }
                if let Some(capacity) = capacity {
                    let extent = |start| {
                        members
                            .iter()
                            .filter(|&&entry| packable(&entries[entry], capacity))
                            .try_fold(start, |n, &entry| {
                                aligned(n, alignment(&entries[entry]))?
                                    .checked_add(entries[entry].source.len())
                                    .context("packed group extent overflow")
                            })
                    };
                    if extent(0)? <= capacity
                        && let Some(block) = current
                        && extent(blocks[block].used)? > capacity
                    {
                        current = None;
                    }
                }
                for entry in members {
                    let packed = capacity.is_some_and(|bytes| packable(&entries[entry], bytes));
                    let count = entries[entry].resident_bytes();
                    let (block, offset) = if packed {
                        let capacity = capacity.unwrap();
                        if let Some(block) = current
                            && aligned(blocks[block].used, alignment(&entries[entry]))?
                                .checked_add(count)
                                .is_none_or(|end| end > capacity)
                        {
                            current = None;
                        }
                        let block = if let Some(block) = current {
                            block
                        } else {
                            let block = blocks.len();
                            blocks.push(Block {
                                owner,
                                members: Vec::new(),
                                bytes: capacity,
                                used: 0,
                                packed: true,
                                replica: Replica::default(),
                                host: None,
                                host_age: 0,
                            });
                            current = Some(block);
                            block
                        };
                        (block, aligned(blocks[block].used, alignment(&entries[entry]))?)
                    } else {
                        let block = blocks.len();
                        blocks.push(Block {
                            owner,
                            members: Vec::new(),
                            bytes: count,
                            used: 0,
                            packed: false,
                            replica: Replica::default(),
                            host: None,
                            host_age: 0,
                        });
                        (block, 0)
                    };
                    entries[entry].slots[owner] = Some(Slot { block, offset });
                    blocks[block].members.push(entry);
                    blocks[block].used = offset.checked_add(count).context("packed weight extent overflow")?;
                    blocks[block].replica.protected = kind != 2;
                }
            }
        }
    }
    if matches!(packing, Some(WeightBlocks::Compact(_))) {
        for block in &mut blocks {
            block.bytes = block.used;
        }
    }
    for group in groups {
        group.blocks = group
            .members
            .iter()
            .map(|&entry| entries[entry].slots[group.owner].expect("planned group member").block)
            .collect();
        group.blocks.sort_unstable();
        group.blocks.dedup();
    }
    Ok(blocks)
}

/// One compact backing per independent whole-layer/expert unit. Cross-unit
/// aliases keep a dedicated canonical backing instead of coupling private tails.
pub(super) fn plan_units(
    entries: &mut [Entry],
    groups: &mut [Group],
    owners: usize,
    units: &[Vec<usize>],
) -> Result<Vec<Block>> {
    use std::collections::{
        BTreeMap,
        BTreeSet,
    };
    ensure!(
        cfg!(target_endian = "little"),
        "packed source weights require native little-endian representation"
    );
    let mut group_unit = (0..groups.len()).map(|i| units.len() + i).collect::<Vec<_>>();
    for (unit, members) in units.iter().enumerate() {
        for &group in members {
            group_unit[group] = unit;
        }
    }
    for entry in entries.iter_mut() {
        entry.slots = vec![None; owners];
    }
    let mut blocks = Vec::new();
    for owner in 0..owners {
        let mut memberships = vec![BTreeSet::new(); entries.len()];
        let mut classes = vec![3; entries.len()];
        for (id, group) in groups.iter().enumerate().filter(|(_, g)| g.owner == owner) {
            for &entry in &group.members {
                memberships[entry].insert(group_unit[id]);
                classes[entry] = classes[entry].min(class(group.residency));
            }
        }
        let mut packed: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (entry, membership) in memberships.iter().enumerate().filter(|(_, m)| !m.is_empty()) {
            // Protected weights share compact base storage; streamed units keep
            // independent eviction. Shared streamed values are never duplicated.
            let unit = if classes[entry] != 2 {
                0
            } else if membership.len() == 1 {
                *membership.first().unwrap() + 1
            } else {
                units.len() + groups.len() + entry + 1
            };
            packed.entry((classes[entry], unit)).or_default().push(entry);
        }
        for ((kind, _), members) in packed {
            let id = blocks.len();
            let mut used = 0usize;
            for &entry in &members {
                let offset = aligned(used, alignment(&entries[entry]))?;
                used = offset
                    .checked_add(entries[entry].source.len())
                    .context("packed unit extent overflow")?;
                entries[entry].slots[owner] = Some(Slot { block: id, offset });
            }
            ensure!(
                used <= isize::MAX as usize,
                "whole streaming unit exceeds addressable capacity"
            );
            let replica = Replica {
                protected: kind != 2,
                ..Replica::default()
            };
            blocks.push(Block {
                owner,
                members,
                bytes: used,
                used,
                packed: true,
                replica,
                host: None,
                host_age: 0,
            });
        }
    }
    for group in groups {
        group.blocks = group
            .members
            .iter()
            .map(|&entry| entries[entry].slots[group.owner].unwrap().block)
            .collect();
        group.blocks.sort_unstable();
        group.blocks.dedup();
    }
    Ok(blocks)
}
