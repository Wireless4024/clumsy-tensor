//! What a tensor holds of a value that may be larger than it.
use crate::Result;
use anyhow::ensure;
use core::ops::Range;
use serde::{
    Deserialize,
    Serialize,
};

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
        (self.ranges.iter())
            .map(|[start, end]| end.saturating_sub(*start))
            .sum()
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

    /// Where each element of the tensor is in the whole value, counted in row-major order, in
    /// the order the tensor lists its elements. The places ascend, so what two parts both hold
    /// is found in one walk over both.
    pub(crate) fn places(&self) -> Box<[usize]> {
        let mut places = vec![0];
        for (axis, extent) in self.whole.iter().enumerate() {
            let held: Box<[usize]> = match self.cuts.iter().find(|cut| cut.axis == axis) {
                Some(cut) => cut.ranges().flatten().collect(),
                None => (0..*extent).collect(),
            };
            let along = |place: usize| held.iter().map(move |index| place * extent + index);
            places = places.into_iter().flat_map(along).collect();
        }
        places.into()
    }

    /// Check a description that was read from a file, or built here, against itself. There is
    /// one way to write the ranges that are held, so that equal ranges compare equal.
    fn validate(&self) -> Result<()> {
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

    #[test]
    fn a_part_lists_its_places_in_the_whole_in_ascending_order() {
        let whole = [3, 2, 4];
        assert_eq!(*Held::entire(&whole).places(), (0..24).collect::<Vec<_>>());
        // Rows 0 and 2, and the last two columns of each.
        let part = Held::new(&whole, [(0, 0..1), (0, 2..3), (2, 2..4)]).unwrap();
        assert_eq!(*part.places(), [2, 3, 6, 7, 18, 19, 22, 23]);
        assert_eq!(part.places().len(), part.dims().iter().product::<usize>());
        assert!(Held::new(&whole, [(1, 0..0)]).unwrap().places().is_empty());
        // A value without axes has one element.
        assert_eq!(*Held::entire(&[]).places(), [0]);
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
