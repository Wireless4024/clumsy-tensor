//! What a tensor holds of a value that may be larger than it.
use crate::Result;
use anyhow::ensure;
use core::ops::Range;
use serde::{
    Deserialize,
    Serialize,
};
use std::borrow::Cow;

/// The part of a whole value that one tensor holds: the dims of the whole and, along each
/// tensor axis the value is cut on, the ranges of the whole that the tensor lists.
///
/// The description names no mesh and no holder. Two tensors that list the same ranges of the
/// same value have equal descriptions, however many pieces each was put together from, and a
/// value held whole is described with no cut. A [`VarStore`](crate::VarStore) keeps it beside
/// the value and writes it into the [`StateInfo`](crate::StateInfo) of a checkpoint, so the
/// file of another holder is told from this one's although their tensors have one shape. An
/// optimizer reads the dims of the whole value from it: its record is then the same wherever
/// the same values are trained, whichever part each process holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Held {
    whole: Box<[usize]>,
    cuts: Box<[HeldAxis]>,
}

/// The ranges of a whole value that are held along one of its tensor axes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeldAxis {
    axis: usize,
    ranges: Box<[[usize; 2]]>,
}

impl HeldAxis {
    /// The tensor axis that is cut.
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// The ranges of the whole value along the axis, ascending, in the order the tensor lists
    /// them. No two touch.
    pub fn ranges(&self) -> impl Iterator<Item = Range<usize>> {
        self.ranges.iter().map(|&[start, end]| start..end)
    }

    fn extent(&self) -> usize {
        // A description that was read and not checked yet may say anything.
        (self.ranges.iter()).fold(0, |extent: usize, [start, end]| {
            extent.saturating_add(end.saturating_sub(*start))
        })
    }
}

/// How many elements a tensor of dims `dims` has, or `None` when that is more than a `usize`
/// counts. A tensor with an empty axis has none, whatever its other axes are.
fn elements(dims: &[usize]) -> Option<usize> {
    if dims.contains(&0) {
        return Some(0);
    }
    (dims.iter()).try_fold(1usize, |count, extent| count.checked_mul(*extent))
}

/// A stretch of one axis that two parts of a value both hold.
struct Shared {
    /// Where it begins along the axis of the first part's tensor.
    at: usize,
    /// Where it begins along the axis of the second part's tensor.
    from: usize,
    len: usize,
}

/// What the ranges `one` and `other` of one axis both hold, ascending. What is next to each
/// other in both tensors is one stretch, as it is across places that both parts leave out.
fn shared(one: &[[usize; 2]], other: &[[usize; 2]]) -> Vec<Shared> {
    let mut shared: Vec<Shared> = Vec::new();
    let (mut at, mut from) = (0, 0);
    // How much of the axis each tensor lists before the range that is looked at.
    let (mut before, mut behind) = (0usize, 0usize);
    while let (Some(&[start, end]), Some(&[first, until])) = (one.get(at), other.get(from)) {
        let (begin, stop) = (start.max(first), end.min(until));
        if begin < stop {
            let next = Shared {
                at: before + (begin - start),
                from: behind + (begin - first),
                len: stop - begin,
            };
            match shared.last_mut() {
                Some(last) if [last.at + last.len, last.from + last.len] == [next.at, next.from] => {
                    last.len += next.len;
                }
                _ => shared.push(next),
            }
        }
        if end <= until {
            before += end.saturating_sub(start);
            at += 1;
        }
        if until <= end {
            behind += until.saturating_sub(first);
            from += 1;
        }
    }
    shared
}

/// The stretches of [`Held::runs`] under one place along the axes before `axis`: `outer` is
/// what the parts share along each axis that is not inside a stretch, `at` and `from` are
/// where that place begins in each tensor, and `mine` and `theirs` are how many elements one
/// step along each axis is in each tensor.
fn stretches(
    outer: &[Vec<Shared>],
    [mine, theirs]: [&[usize]; 2],
    axis: usize,
    [at, from]: [usize; 2],
    run: &mut impl FnMut(usize, usize, usize),
) {
    for shared in &outer[axis] {
        let (at, from) = (at + shared.at * mine[axis], from + shared.from * theirs[axis]);
        if axis + 1 == outer.len() {
            // One step along the last of these axes is all of the axes after it, in both.
            run(at, from, shared.len * mine[axis]);
            continue;
        }
        for index in 0..shared.len {
            let below = [at + index * mine[axis], from + index * theirs[axis]];
            stretches(outer, [mine, theirs], axis + 1, below, run);
        }
    }
}

impl Held {
    /// A value of dims `whole` that is held whole.
    pub fn entire(whole: &[usize]) -> Self {
        Self {
            whole: whole.into(),
            cuts: [].into(),
        }
    }

    /// A value of dims `whole` of which a part is held: each of `cuts` is a tensor axis and a
    /// range of the whole along it, and the ranges of one axis come in the order the tensor
    /// lists them. Ranges that touch are one range, and an axis that is held from end to end
    /// is not cut, which an axis without elements always is. An empty range inside its axis
    /// adds nothing to what is held along it, which is nothing at all when it is the only one.
    /// A range that runs backward or ends beyond its axis is refused, empty or not.
    pub fn new(whole: &[usize], cuts: impl IntoIterator<Item = (usize, Range<usize>)>) -> Result<Self> {
        let mut kept: Vec<(usize, Vec<[usize; 2]>)> = Vec::new();
        for (axis, range) in cuts {
            let at = kept.iter().position(|(known, _)| *known == axis);
            let at = at.unwrap_or_else(|| {
                kept.push((axis, Vec::new()));
                kept.len() - 1
            });
            let joined = &mut kept[at].1;
            // A range that holds nothing is still a range of the axis: one that is not says
            // that the caller counted wrongly, which holding nothing would hide.
            if let Some(&extent) = whole.get(axis) {
                ensure!(
                    range.start <= range.end && range.end <= extent,
                    "the range {}..{} is not inside axis {axis} of extent {extent}",
                    range.start,
                    range.end
                );
            }
            if range.is_empty() {
                continue;
            }
            match joined.last_mut() {
                Some([_, end]) if *end == range.start => *end = range.end,
                _ => joined.push([range.start, range.end]),
            }
        }
        kept.retain(|(axis, joined)| {
            let entire = whole
                .get(*axis)
                .is_some_and(|extent| (*extent == 0 && joined.is_empty()) || *joined == [[0, *extent]]);
            !entire
        });
        kept.sort_by_key(|(axis, _)| *axis);
        let cuts = kept.into_iter().map(|(axis, joined)| {
            let ranges = joined.into();
            HeldAxis { axis, ranges }
        });
        let held = Self {
            whole: whole.into(),
            cuts: cuts.collect(),
        };
        held.validate()?;
        Ok(held)
    }

    /// The dims of the whole value.
    pub fn whole(&self) -> &[usize] {
        &self.whole
    }

    /// The tensor axes the value is cut on, ascending.
    pub fn cuts(&self) -> &[HeldAxis] {
        &self.cuts
    }

    /// Whether less than the whole value is held.
    pub fn is_cut(&self) -> bool {
        !self.cuts.is_empty()
    }

    /// The dims of the tensor that holds this part.
    pub fn dims(&self) -> Vec<usize> {
        let mut dims = self.whole.to_vec();
        for cut in &self.cuts {
            if let Some(extent) = dims.get_mut(cut.axis) {
                *extent = cut.extent();
            }
        }
        dims
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    /// How many elements the tensor that holds this part has, or `None` when that is more
    /// than a `usize` counts, which a description that was [checked](Self::check) never says.
    pub(crate) fn elements(&self) -> Option<usize> {
        elements(&self.dims())
    }

    /// How many elements the whole value has, or `None` when that is more than a `usize`
    /// counts.
    pub(crate) fn elements_of_whole(&self) -> Option<usize> {
        elements(&self.whole)
    }

    /// The ranges of the whole that are held along `axis`, ascending.
    fn along(&self, axis: usize) -> Cow<'_, [[usize; 2]]> {
        match (self.cuts.iter().find(|cut| cut.axis == axis), self.whole.get(axis)) {
            (Some(cut), _) => Cow::Borrowed(&cut.ranges),
            (None, Some(&extent)) if extent > 0 => Cow::Owned(vec![[0, extent]]),
            (None, _) => Cow::Borrowed(&[]),
        }
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    /// Whether this part and `other`, a part of the same whole value, both hold an element.
    /// A part holds every combination of what it holds along each axis, so two parts share an
    /// element when they share a place along every axis. A value without axes is one element.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        (0..self.whole.len()).all(|axis| !shared(&self.along(axis), &other.along(axis)).is_empty())
    }

    /// Call `run` with every stretch of elements that this part and `saved`, a part of the
    /// same whole value, both hold and that the tensors of both list without a gap: where the
    /// stretch begins in the tensor of this part, where it begins in the tensor of `saved`,
    /// and how many elements it is, counted in row-major order. Each element both hold is in
    /// one stretch.
    ///
    /// The stretches come from the ranges, and no element is listed to find them. The
    /// trailing axes that both tensors list alike from end to end, held whole or cut the same
    /// way, are inside one stretch, so two tensors that hold all of a value share one stretch
    /// however many elements it has. Both
    /// descriptions are of tensors that exist, so their element counts are counted.
    pub(crate) fn runs(&self, saved: &Self, mut run: impl FnMut(usize, usize, usize)) {
        let rank = self.whole.len();
        let (mine, theirs) = (self.dims(), saved.dims());
        let along = |axis| shared(&self.along(axis), &saved.along(axis));
        let mut outer: Vec<Vec<Shared>> = (0..rank).map(along).collect();
        if outer.iter().any(Vec::is_empty) {
            return;
        }
        // The trailing axes that both tensors list from end to end, and alike.
        let listed = |axis: usize, shared: &[Shared]| {
            let [all] = shared else {
                return false;
            };
            [all.at, all.from] == [0, 0] && [all.len; 2] == [mine[axis], theirs[axis]]
        };
        while outer.last().is_some_and(|shared| listed(outer.len() - 1, shared)) {
            outer.pop();
        }
        if outer.is_empty() {
            return run(0, 0, mine.iter().product());
        }
        // How many elements one step along each axis is, in each tensor.
        let steps =
            |dims: &[usize]| -> Box<[usize]> { (1..=rank).map(|after| dims[after..].iter().product()).collect() };
        stretches(&outer, [&steps(&mine), &steps(&theirs)], 0, [0, 0], &mut run);
    }

    /// The flat elements and their block indices, both in the whole value's row-major
    /// order. A local block is a global block only if every gap falls between blocks.
    /// Only the last block of the whole value may be short; if present it is last here too.
    pub(crate) fn block_ranges(&self, width: usize) -> Result<(Self, Self)> {
        let total = self.elements_of_whole().expect("validated parameter dimensions");
        let mut runs = Vec::new();
        self.runs(&Self::entire(self.whole()), |_, start, len| {
            runs.push((0, start..start + len))
        });
        if runs.is_empty() {
            // No cut would mean that every element is present.
            runs.push((0, 0..0));
        }
        // Coalesce adjacent runs before checking boundaries. Scaling the remaining
        // gaps preserves their order and cannot close any of them.
        let elements = Self::new(&[total], runs)?;
        let mut blocks = elements.clone();
        blocks.whole[0] = total.div_ceil(width);
        for cut in &mut blocks.cuts {
            for [start, end] in &mut cut.ranges {
                ensure!(
                    start.is_multiple_of(width) && (*end == total || end.is_multiple_of(width)),
                    "range {start}..{end} of {total} splits a global block of {width} elements"
                );
                *start /= width;
                *end = end.div_ceil(width);
            }
        }
        Ok((elements, blocks))
    }

    /// Check a description that was read from a file, or built here, against itself. There is
    /// one way to write the ranges that are held, so that equal ranges compare equal. A whole
    /// with more elements than a `usize` counts is no value a tensor here holds a part of.
    fn validate(&self) -> Result<()> {
        ensure!(
            self.elements_of_whole().is_some(),
            "a value of dims {:?} has more elements than this host counts",
            self.whole
        );
        let mut after = 0;
        for cut in &self.cuts {
            let axis = cut.axis;
            let whole = self.whole.get(axis).copied();
            ensure!(
                whole.is_some(),
                "a value of rank {} is cut on axis {axis}",
                self.whole.len()
            );
            ensure!(
                axis >= after,
                "a value is cut on axis {axis} twice, or its cuts are not in order"
            );
            after = axis + 1;
            let whole = whole.unwrap_or(0);
            let mut from = 0;
            for (at, &[start, end]) in cut.ranges.iter().enumerate() {
                ensure!(
                    start < end && end <= whole,
                    "the range {start}..{end} is not inside axis {axis} of extent {whole}"
                );
                ensure!(
                    at == 0 || start > from,
                    "the ranges held along axis {axis} touch or are not in order at {start}"
                );
                from = end;
            }
            ensure!(
                whole != 0 && *cut.ranges != [[0, whole]],
                "axis {axis} is held from end to end and is written as a cut"
            );
        }
        Ok(())
    }

    /// Check the description against the dims `held` of the tensor it describes.
    pub(crate) fn check(&self, held: &[usize]) -> Result<()> {
        self.validate()?;
        let dims = self.dims();
        ensure!(
            dims == held,
            "a tensor of dims {held:?} is described as holding dims {dims:?} of a value of dims {:?}",
            self.whole
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where each element of the tensor of `held` is in the whole value, counted in row-major
    /// order, in the order the tensor lists its elements: one place for each element, which
    /// is what the answers from the ranges are held against.
    fn places(held: &Held) -> Vec<usize> {
        let mut places = vec![0];
        for (axis, extent) in held.whole.iter().enumerate() {
            let along: Vec<usize> = match held.cuts.iter().find(|cut| cut.axis == axis) {
                Some(cut) => cut.ranges().flatten().collect(),
                None => (0..*extent).collect(),
            };
            let under = |place: usize| along.iter().map(move |index| place * extent + index);
            places = places.into_iter().flat_map(under).collect();
        }
        places
    }

    #[test]
    fn a_part_lists_its_places_in_the_whole_in_ascending_order() {
        let whole = [3, 2, 4];
        assert_eq!(places(&Held::entire(&whole)), (0..24).collect::<Vec<_>>());
        // Rows 0 and 2, and the last two columns of each.
        let part = Held::new(&whole, [(0, 0..1), (0, 2..3), (2, 2..4)]).unwrap();
        assert_eq!(places(&part), [2, 3, 6, 7, 18, 19, 22, 23]);
        assert_eq!(part.elements(), Some(8));
        assert_eq!(part.elements_of_whole(), Some(24));
        assert_eq!(Held::new(&whole, [(1, 0..0)]).unwrap().elements(), Some(0));
        // A value without axes has one element.
        assert_eq!(places(&Held::entire(&[])), [0]);
        assert_eq!(Held::entire(&[]).elements(), Some(1));
    }

    #[test]
    fn what_two_parts_share_is_found_from_their_ranges() {
        let whole = [3, 2, 4];
        let cuts: [&[(usize, Range<usize>)]; 10] = [
            &[],
            &[(0, 0..1), (0, 2..3), (2, 2..4)],
            &[(0, 1..2)],
            &[(0, 0..2)],
            &[(1, 0..1)],
            &[(1, 1..2), (2, 0..3)],
            &[(2, 1..2), (2, 3..4)],
            &[(2, 0..2)],
            &[(0, 2..3), (1, 0..1), (2, 0..1)],
            &[(1, 0..0)],
        ];
        let parts = cuts.map(|cuts| Held::new(&whole, cuts.iter().cloned()).unwrap());
        for wanted in &parts {
            for saved in &parts {
                let (mine, theirs) = (places(wanted), places(saved));
                let both = mine.iter().filter(|place| theirs.contains(place)).count();
                assert_eq!(wanted.overlaps(saved), both > 0, "{wanted:?} {saved:?}");
                // The tensor of `saved` holds the place of each of its elements, and the
                // stretches copy what both hold to where the tensor of `wanted` lists it.
                let mut into = vec![usize::MAX; mine.len()];
                let mut copied = 0;
                wanted.runs(saved, |at, from, len| {
                    assert!(len > 0, "{wanted:?} {saved:?}");
                    assert!(into[at..at + len].iter().all(|place| *place == usize::MAX));
                    into[at..at + len].copy_from_slice(&theirs[from..from + len]);
                    copied += len;
                });
                assert_eq!(copied, both, "{wanted:?} {saved:?}");
                let expected = mine.iter().map(|place| match theirs.contains(place) {
                    true => *place,
                    false => usize::MAX,
                });
                assert_eq!(into, expected.collect::<Vec<_>>(), "{wanted:?} {saved:?}");
                assert_eq!(wanted.elements(), Some(mine.len()));
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn what_a_value_held_whole_shares_does_not_grow_with_its_elements() {
        // More elements than a list of them could be kept of.
        let whole = [1 << 31, 1 << 31];
        let entire = Held::entire(&whole);
        assert_eq!(entire.elements(), Some(1 << 62));
        assert_eq!(entire.elements_of_whole(), Some(1 << 62));
        assert!(entire.overlaps(&entire));
        let stretches = |wanted: &Held, saved: &Held| {
            let mut stretches = Vec::new();
            wanted.runs(saved, |at, from, len| stretches.push((at, from, len)));
            stretches
        };
        assert_eq!(stretches(&entire, &entire), [(0, 0, 1 << 62)]);
        // Rows of it are one stretch for each range of rows.
        let rows = Held::new(&whole, [(0, 0..5), (0, 7..9)]).unwrap();
        assert_eq!(rows.elements(), Some(7 << 31));
        assert!(entire.overlaps(&rows) && rows.overlaps(&entire));
        assert_eq!(
            stretches(&entire, &rows),
            [(0, 0, 5 << 31), (7 << 31, 5 << 31, 2 << 31)]
        );
        assert_eq!(stretches(&rows, &rows), [(0, 0, 7 << 31)]);
        let others = Held::new(&whole, [(0, 5..7)]).unwrap();
        assert!(!rows.overlaps(&others));
        assert_eq!(stretches(&rows, &others), []);
        // Where a stretch begins counts what each tensor lists before it, ranges that
        // ended and the start of the one it is in.
        let one = Held::new(&[9], [(0, 0..2), (0, 4..8)]).unwrap();
        let other = Held::new(&[9], [(0, 1..2), (0, 5..7)]).unwrap();
        assert_eq!(stretches(&one, &other), [(1, 0, 1), (3, 1, 2)]);
        assert_eq!(stretches(&other, &one), [(0, 1, 1), (1, 3, 2)]);
        // A value without axes is one element, and an empty axis leaves none to count.
        let scalar = Held::entire(&[]);
        assert_eq!(stretches(&scalar, &scalar), [(0, 0, 1)]);
        assert_eq!(Held::entire(&[0, usize::MAX]).elements_of_whole(), Some(0));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_whole_with_more_elements_than_the_host_counts_is_refused() {
        // A small part of a whole nobody could hold, as a file that was damaged says it.
        let written = r#"{"whole":[9223372036854775808,4],"cuts":[{"axis":0,"ranges":[[0,1]]}]}"#;
        let held: Held = serde_json::from_str(written).unwrap();
        assert_eq!(held.dims(), [1, 4]);
        assert_eq!(held.elements_of_whole(), None);
        let told = held.check(&[1, 4]).unwrap_err().to_string();
        assert!(told.contains("has more elements than this host counts"), "{told}");
        assert!(Held::new(&[1 << 63, 4], [(0, 0..1)]).is_err());
        assert!(Held::entire(&[1 << 63, 4]).check(&[1 << 63, 4]).is_err());
        // An empty axis leaves nothing to count.
        Held::entire(&[0, usize::MAX]).check(&[0, usize::MAX]).unwrap();
    }

    #[test]
    fn equal_parts_are_written_one_way() {
        let whole = [6, 4];
        // Pieces that touch are one range, however many they were.
        let pieces = Held::new(&whole, [(0, 0..1), (0, 1..3), (0, 5..6)]).unwrap();
        let ranges = Held::new(&whole, [(0, 0..3), (0, 3..3), (0, 5..6)]).unwrap();
        assert_eq!(pieces, ranges);
        assert!(pieces.is_cut());
        assert_eq!(pieces.dims(), [4, 4]);
        assert_eq!(pieces.cuts()[0].ranges().collect::<Vec<_>>(), [0..3, 5..6]);
        // An axis held from end to end is not cut.
        let all = Held::new(&whole, [(1, 0..2), (1, 2..4)]).unwrap();
        assert_eq!(all, Held::entire(&whole));
        assert!(!all.is_cut());
        // Cuts are kept in the order of their axes, however the ranges came.
        let both = Held::new(&whole, [(1, 1..2), (0, 2..4), (1, 3..4)]).unwrap();
        assert_eq!(both.cuts().iter().map(HeldAxis::axis).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(both.dims(), [2, 2]);
        // Nothing may be held along an axis.
        let none = Held::new(&whole, [(0, 0..0)]).unwrap();
        assert!(none.is_cut());
        assert_eq!(none.dims(), [0, 4]);
        // An axis without elements is held from end to end by whoever holds the value.
        assert_eq!(Held::new(&[0, 4], [(0, 0..0)]).unwrap(), Held::entire(&[0, 4]));
        // A range outside it is refused as one outside any other axis is.
        assert!(Held::new(&[0, 4], [(0, 3..7)]).is_err());
    }

    #[test]
    fn a_description_that_does_not_fit_is_refused() {
        let whole = [6, 4];
        assert!(Held::new(&whole, [(2, 0..1)]).is_err());
        assert!(Held::new(&whole, [(0, 4..7)]).is_err());
        // A range that holds nothing is refused where one that holds something would be.
        let backward = Range { start: 4, end: 2 };
        assert!(Held::new(&whole, [(0, backward)]).is_err());
        assert!(Held::new(&whole, [(0, 9..9)]).is_err());
        assert!(Held::new(&whole, [(0, 7..7)]).is_err());
        assert!(Held::new(&whole, [(0, 6..6), (0, 0..2)]).is_ok());
        assert!(Held::new(&whole, [(0, 3..5), (0, 0..2)]).is_err());
        assert!(Held::new(&whole, [(0, 0..3), (0, 2..5)]).is_err());
        let held = Held::new(&whole, [(0, 0..2), (0, 4..6)]).unwrap();
        held.check(&[4, 4]).unwrap();
        assert!(held.check(&[2, 4]).is_err());
        assert!(held.check(&[4]).is_err());
        // What a file says is checked as what is built here is.
        let touching = r#"{"whole":[6,4],"cuts":[{"axis":0,"ranges":[[0,2],[2,4]]}]}"#;
        let read: Held = serde_json::from_str(touching).unwrap();
        assert!(read.check(&[4, 4]).is_err());
        let entire = r#"{"whole":[6,4],"cuts":[{"axis":1,"ranges":[[0,4]]}]}"#;
        let read: Held = serde_json::from_str(entire).unwrap();
        assert!(read.check(&[6, 4]).is_err());
        let twice = r#"{"whole":[6,4],"cuts":[{"axis":0,"ranges":[[0,2]]},{"axis":0,"ranges":[[4,6]]}]}"#;
        let read: Held = serde_json::from_str(twice).unwrap();
        assert!(read.check(&[4, 4]).is_err());
        // A range that runs backward has no extent, and is refused as any other is.
        let backward = r#"{"whole":[6,4],"cuts":[{"axis":0,"ranges":[[4,2]]}]}"#;
        let read: Held = serde_json::from_str(backward).unwrap();
        assert_eq!(read.dims(), [0, 4]);
        assert!(read.check(&[0, 4]).is_err());
        let empty = r#"{"whole":[0,4],"cuts":[{"axis":0,"ranges":[]}]}"#;
        let read: Held = serde_json::from_str(empty).unwrap();
        assert!(read.check(&[0, 4]).is_err());
    }
}
