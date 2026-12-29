//! Piece maps: how one tensor axis is cut into logical pieces, and who holds each piece.

use core::ops::Range;

use super::MeshError;
use super::canon::{
    Canon,
    Sink,
};

/// The cut of one tensor axis into logical pieces, with the holder of each piece.
///
/// Piece `k` covers the same global indices wherever the map is used, so the pieces of one axis
/// can be reduced, saved and copied one by one. A holder is an index along the mesh axis the value
/// is spread over. One holder may hold several pieces, and they need not be adjacent.
///
/// No cut falls inside a granule: the granule is the smallest run of elements the encoding of
/// the axis allows to be separated, such as one block of a block-scaled format.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PieceMap {
    granule: usize,
    /// Piece `k` covers `bounds[k]..bounds[k + 1]`. The first bound is zero and the last is the
    /// extent of the axis.
    bounds: Box<[usize]>,
    holders: Box<[u32]>,
    holder_extent: u32,
}

impl PieceMap {
    /// Give each holder one contiguous, nonempty piece, in holder order.
    /// For example, `from_shares(10, &[40, 60])` puts the cut at 4.
    /// Each cut rounds down the *cumulative* share of `extent`, so no
    /// elements are lost to rounding. A share that gets nothing is an error.
    pub fn from_shares(extent: usize, shares: &[u32]) -> Result<Self, MeshError> {
        let count = u32::try_from(shares.len())
            .ok()
            .filter(|&n| n != 0)
            .ok_or(MeshError::ShareCount(shares.len()))?;
        // At most u32::MAX shares of u32::MAX: their sum fits 64 bits,
        // and multiplying by any supported axis extent fits 128.
        let total: u128 = shares.iter().copied().map(u128::from).sum();
        let mut bounds = Vec::with_capacity(shares.len() + 1);
        bounds.push(0);
        let mut cumulative = 0u128;
        for (holder, &share) in (0..count).zip(shares) {
            if share == 0 {
                return Err(MeshError::EmptyShare(holder));
            }
            cumulative += u128::from(share);
            let end = (extent as u128 * cumulative / total) as usize;
            if end == bounds[holder as usize] {
                return Err(MeshError::EmptyShare(holder));
            }
            bounds.push(end);
        }
        Ok(Self {
            granule: 1,
            bounds: bounds.into(),
            holders: (0..count).collect(),
            holder_extent: count,
        })
    }

    /// Cuts an axis of `extent` elements at each of `cuts`, giving one more piece than there are
    /// cuts. `holders` names the holder of each piece among the `holder_extent` indices of the
    /// spread axis.
    ///
    /// The cuts must increase strictly, lie strictly inside the axis and be multiples of
    /// `granule`.
    pub fn new(
        extent: usize,
        granule: usize,
        cuts: &[usize],
        holders: &[u32],
        holder_extent: u32,
    ) -> Result<Self, MeshError> {
        if granule == 0 {
            return Err(MeshError::ZeroGranule);
        }
        let mut bounds = Vec::with_capacity(cuts.len() + 2);
        bounds.push(0);
        let mut previous = 0;
        for &cut in cuts {
            if cut <= previous || cut >= extent {
                return Err(MeshError::CutOutOfOrder { cut, previous, extent });
            }
            if !cut.is_multiple_of(granule) {
                return Err(MeshError::SplitGranule { cut, granule });
            }
            bounds.push(cut);
            previous = cut;
        }
        bounds.push(extent);
        let pieces = bounds.len() - 1;
        if holders.len() != pieces {
            return Err(MeshError::HolderCount {
                pieces,
                holders: holders.len(),
            });
        }
        if let Some((piece, &holder)) = holders.iter().enumerate().find(|&(_, &holder)| holder >= holder_extent) {
            return Err(MeshError::HolderOutOfAxis {
                piece,
                holder,
                extent: holder_extent,
            });
        }
        Ok(Self {
            granule,
            bounds: bounds.into(),
            holders: holders.into(),
            holder_extent,
        })
    }

    /// The whole axis as one piece with a single holder: the map of a World of one.
    pub fn whole(extent: usize) -> Self {
        Self {
            granule: 1,
            bounds: [0, extent].into(),
            holders: [0].into(),
            holder_extent: 1,
        }
    }

    /// The length of the logical axis.
    pub fn extent(&self) -> usize {
        self.bounds[self.bounds.len() - 1]
    }

    /// Whether these pieces cover exactly one tensor axis of the logical value.
    pub fn fits(&self, dims: &[usize], tensor_axis: usize) -> bool {
        dims.get(tensor_axis) == Some(&self.extent())
    }

    pub fn granule(&self) -> usize {
        self.granule
    }

    pub fn piece_count(&self) -> usize {
        self.holders.len()
    }

    /// The number of indices along the spread axis, whether or not each of them holds a piece.
    pub fn holder_extent(&self) -> u32 {
        self.holder_extent
    }

    /// The global indices a piece covers.
    pub fn range(&self, piece: usize) -> Option<Range<usize>> {
        (piece < self.piece_count()).then(|| self.bounds[piece]..self.bounds[piece + 1])
    }

    pub fn holder(&self, piece: usize) -> Option<u32> {
        self.holders.get(piece).copied()
    }

    /// The piece that covers a global index.
    pub fn piece_of(&self, global: usize) -> Option<usize> {
        (global < self.extent()).then(|| self.bounds.partition_point(|&bound| bound <= global) - 1)
    }

    /// Whether both maps cut the axis into the same pieces with the same granule, whoever
    /// holds them.
    pub fn same_cut(&self, other: &Self) -> bool {
        self.granule == other.granule && self.bounds == other.bounds
    }

    /// Whether both maps cut the axis into the same pieces and give every piece the same holder.
    /// The granule may differ: it limits where a cut may fall, not what a holder has.
    pub fn same_pieces(&self, other: &Self) -> bool {
        self.bounds == other.bounds && self.holders == other.holders && self.holder_extent == other.holder_extent
    }

    /// Unit carriers must agree on the holder of every index, even when one
    /// marks a boundary between neighbouring pieces on the same holder.
    pub(super) fn same_holders(&self, other: &Self) -> bool {
        fn runs(map: &PieceMap) -> impl Iterator<Item = (usize, u32)> + '_ {
            map.holders
                .iter()
                .enumerate()
                .filter_map(|(i, &holder)| (i == 0 || map.holders[i - 1] != holder).then_some((map.bounds[i], holder)))
        }
        self.extent() == other.extent() && self.holder_extent == other.holder_extent && runs(self).eq(runs(other))
    }

    /// What one holder holds. A holder with no piece gets an empty set.
    pub fn held_by(&self, holder: u32) -> PieceSet {
        let mut pieces = Vec::new();
        let mut len = 0;
        for (piece, &held_at) in self.holders.iter().enumerate() {
            if held_at == holder {
                let global = self.bounds[piece]..self.bounds[piece + 1];
                let local = len;
                len += global.len();
                pieces.push(HeldPiece { piece, global, local });
            }
        }
        PieceSet {
            pieces: pieces.into(),
            len,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HeldPiece {
    piece: usize,
    global: Range<usize>,
    /// Where the piece starts along the holder's local axis.
    local: usize,
}

/// The pieces one holder holds, and the index map between its local axis and the logical one.
///
/// The local axis lists the held pieces in global order with nothing between them, so a holder of
/// pieces that are not adjacent still has a dense local tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PieceSet {
    pieces: Box<[HeldPiece]>,
    len: usize,
}

impl PieceSet {
    /// The length of the holder's local axis.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The held pieces, in global order.
    pub fn pieces(&self) -> impl Iterator<Item = usize> {
        self.pieces.iter().map(|held| held.piece)
    }

    /// The global range and the local range of each held piece, in global order.
    pub fn ranges(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        self.pieces
            .iter()
            .map(|held| (held.global.clone(), held.local..held.local + held.global.len()))
    }

    /// Whether the held pieces form one unbroken run of global indices.
    pub fn is_contiguous(&self) -> bool {
        self.pieces
            .windows(2)
            .all(|pair| pair[0].global.end == pair[1].global.start)
    }

    pub fn to_global(&self, local: usize) -> Option<usize> {
        if local >= self.len {
            return None;
        }
        let held = &self.pieces[self.pieces.partition_point(|held| held.local <= local) - 1];
        Some(held.global.start + (local - held.local))
    }

    pub fn to_local(&self, global: usize) -> Option<usize> {
        let after = self.pieces.partition_point(|held| held.global.start <= global);
        let held = self.pieces.get(after.checked_sub(1)?)?;
        (global < held.global.end).then(|| held.local + (global - held.global.start))
    }
}

impl Canon for PieceMap {
    fn canon(&self, out: &mut Sink) {
        let Self {
            granule,
            bounds,
            holders,
            holder_extent,
        } = self;
        out.size(*granule);
        out.put(&bounds[..]);
        out.put(&holders[..]);
        out.u32(*holder_extent);
    }
}
