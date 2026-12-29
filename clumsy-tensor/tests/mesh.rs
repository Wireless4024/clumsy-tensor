//! Mesh labels as plain data: identity, piece maps, layouts and exchange keys.

use std::collections::HashSet;
use std::sync::Arc;

use clumsy_tensor::mesh::{
    ExchangeKey,
    MeshAxis,
    MeshCoord,
    MeshError,
    MeshLayout,
    MeshShape,
    PieceMap,
    PieceSet,
    ReduceKind,
    Spread,
};

/// Contiguous halves, interleaved pieces, a holder with nothing, and unequal shares.
fn maps() -> Vec<PieceMap> {
    vec![
        PieceMap::whole(7),
        PieceMap::new(8, 1, &[4], &[0, 1], 2).unwrap(),
        PieceMap::new(14, 4, &[4, 8, 12], &[0, 1, 0, 1], 2).unwrap(),
        PieceMap::new(10, 2, &[2, 6], &[2, 0, 2], 3).unwrap(),
        PieceMap::new(9, 1, &[1, 2, 8], &[1, 1, 0, 1], 2).unwrap(),
        PieceMap::new(0, 1, &[], &[0], 1).unwrap(),
    ]
}

#[test]
fn pieces_cover_the_axis_exactly_once() {
    for map in maps() {
        let mut held = vec![0usize; map.extent()];
        let mut local_total = 0;
        for holder in 0..map.holder_extent() {
            let set = map.held_by(holder);
            local_total += set.len();
            for (global, local) in set.ranges() {
                assert_eq!(global.len(), local.len());
                for index in global {
                    held[index] += 1;
                }
            }
        }
        assert!(held.iter().all(|&count| count == 1), "{map:?}");
        assert_eq!(local_total, map.extent());

        let mut next = 0;
        for piece in 0..map.piece_count() {
            let range = map.range(piece).unwrap();
            assert_eq!(range.start, next);
            assert!(range.start == 0 || range.start.is_multiple_of(map.granule()));
            next = range.end;
        }
        assert_eq!(next, map.extent());
        assert_eq!(map.range(map.piece_count()), None);
    }
}

#[test]
fn local_and_global_indices_map_both_ways() {
    for map in maps() {
        for holder in 0..map.holder_extent() {
            let set = map.held_by(holder);
            let mut previous = None;
            for local in 0..set.len() {
                let global = set.to_global(local).unwrap();
                assert_eq!(set.to_local(global), Some(local));
                assert_eq!(map.holder(map.piece_of(global).unwrap()), Some(holder));
                assert!(previous < Some(global), "local order follows global order");
                previous = Some(global);
            }
            assert_eq!(set.to_global(set.len()), None);
            assert_eq!(set.is_empty(), set.ranges().all(|(global, _)| global.is_empty()));
        }
        for global in 0..map.extent() {
            let piece = map.piece_of(global).unwrap();
            assert!(map.range(piece).unwrap().contains(&global));
            let holder = map.holder(piece).unwrap();
            for other in 0..map.holder_extent() {
                assert_eq!(map.held_by(other).to_local(global).is_some(), other == holder);
            }
        }
        assert_eq!(map.piece_of(map.extent()), None);
        assert_eq!(map.held_by(0).to_local(map.extent()), None);
    }
}

#[test]
fn a_holder_of_separate_pieces_has_a_dense_local_axis() {
    let map = PieceMap::new(14, 4, &[4, 8, 12], &[0, 1, 0, 1], 2).unwrap();
    let even = map.held_by(0);
    assert_eq!(even.pieces().collect::<Vec<_>>(), [0, 2]);
    assert_eq!(even.ranges().collect::<Vec<_>>(), [(0..4, 0..4), (8..12, 4..8)]);
    assert!(!even.is_contiguous());
    assert_eq!(
        (0..even.len())
            .map(|local| even.to_global(local).unwrap())
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 8, 9, 10, 11]
    );
    assert_eq!(even.to_local(5), None);

    let odd = map.held_by(1);
    assert_eq!(odd.ranges().collect::<Vec<_>>(), [(4..8, 0..4), (12..14, 4..6)]);
    assert_eq!(odd.to_local(13), Some(5));

    let neighbours = PieceMap::new(9, 1, &[1, 2, 8], &[1, 1, 0, 1], 2).unwrap().held_by(1);
    assert_eq!(neighbours.pieces().collect::<Vec<_>>(), [0, 1, 3]);
    assert!(!neighbours.is_contiguous());
    assert!(
        PieceMap::new(8, 1, &[4], &[0, 0], 2)
            .unwrap()
            .held_by(0)
            .is_contiguous()
    );

    let nothing = PieceMap::new(10, 2, &[2, 6], &[2, 0, 2], 3).unwrap().held_by(1);
    assert!(nothing.is_empty());
    assert_eq!(nothing.pieces().count(), 0);
    assert_eq!(nothing.to_global(0), None);
    assert_eq!(nothing.to_local(0), None);
}

#[test]
fn shares_round_at_the_cut_and_never_drop_a_sample() {
    let hand = PieceMap::new(11, 1, &[2, 6], &[0, 1, 2], 3).unwrap();
    assert_eq!(PieceMap::from_shares(11, &[1, 2, 2]).unwrap(), hand);
    let large = PieceMap::from_shares(usize::MAX, &[u32::MAX; 3]).unwrap();
    assert_eq!(large.held_by(1).len(), usize::MAX / 3);
    assert_eq!(PieceMap::from_shares(4, &[7]).unwrap(), PieceMap::whole(4));
    assert_eq!(PieceMap::from_shares(4, &[]), Err(MeshError::ShareCount(0)));
    assert_eq!(PieceMap::from_shares(4, &[0]), Err(MeshError::EmptyShare(0)));
    assert_eq!(PieceMap::from_shares(4, &[3, 0]), Err(MeshError::EmptyShare(1)));
    assert_eq!(PieceMap::from_shares(4, &[5, 1, 4]), Err(MeshError::EmptyShare(1)));
}

#[test]
fn a_map_that_is_not_a_cut_is_refused() {
    assert_eq!(PieceMap::new(8, 0, &[4], &[0, 1], 2), Err(MeshError::ZeroGranule));
    assert_eq!(
        PieceMap::new(8, 4, &[6], &[0, 1], 2),
        Err(MeshError::SplitGranule { cut: 6, granule: 4 })
    );
    assert_eq!(
        PieceMap::new(8, 1, &[4, 4], &[0, 1, 0], 2),
        Err(MeshError::CutOutOfOrder {
            cut: 4,
            previous: 4,
            extent: 8
        })
    );
    assert_eq!(
        PieceMap::new(8, 1, &[0], &[0, 1], 2),
        Err(MeshError::CutOutOfOrder {
            cut: 0,
            previous: 0,
            extent: 8
        })
    );
    assert_eq!(
        PieceMap::new(8, 1, &[8], &[0, 1], 2),
        Err(MeshError::CutOutOfOrder {
            cut: 8,
            previous: 0,
            extent: 8
        })
    );
    assert_eq!(
        PieceMap::new(8, 1, &[4], &[0], 2),
        Err(MeshError::HolderCount { pieces: 2, holders: 1 })
    );
    assert_eq!(
        PieceMap::new(8, 1, &[4], &[0, 2], 2),
        Err(MeshError::HolderOutOfAxis {
            piece: 1,
            holder: 2,
            extent: 2
        })
    );
}

#[test]
fn the_same_cut_may_have_other_holders() {
    let here = PieceMap::new(12, 4, &[4, 8], &[0, 1, 0], 2).unwrap();
    let there = PieceMap::new(12, 4, &[4, 8], &[1, 1, 0], 2).unwrap();
    assert!(here.same_cut(&there));
    assert_ne!(here, there);
    assert!(!here.same_cut(&PieceMap::new(12, 4, &[8], &[0, 1], 2).unwrap()));
    assert!(!here.same_cut(&PieceMap::new(12, 2, &[4, 8], &[0, 1, 0], 2).unwrap()));
}

#[test]
fn a_world_of_one_holds_every_value_whole() {
    assert_eq!(MeshShape::ONE, MeshShape::new(1, 1, 1).unwrap());
    assert_eq!(MeshShape::ONE.coords().collect::<Vec<_>>(), [MeshCoord::ORIGIN]);

    let map = PieceMap::whole(5);
    assert_eq!((map.extent(), map.piece_count(), map.holder_extent()), (5, 1, 1));
    let set = map.held_by(0);
    assert!(set.is_contiguous());
    assert_eq!(
        (0..5).map(|local| set.to_global(local).unwrap()).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );

    let layout = MeshLayout::world_of_one();
    assert_eq!(layout, MeshLayout::at(MeshShape::ONE, MeshCoord::ORIGIN).unwrap());
    assert!(layout.holds(MeshCoord::ORIGIN));
    for axis in MeshAxis::ALL {
        assert_eq!(layout.pinned(axis), Some(0));
        assert_eq!(layout.spread(axis), None);
    }
    assert_eq!(layout.partial_kind(), None);

    let sharded = layout
        .across(
            MeshAxis::Slice,
            Spread::Shard {
                tensor_axis: 0,
                pieces: Arc::new(map),
            },
        )
        .unwrap();
    assert_eq!(sharded.piece_set(MeshAxis::Slice, MeshCoord::ORIGIN), Some(set));
}

#[test]
fn a_mesh_lists_its_coordinates_in_order() {
    assert_eq!(MeshShape::new(2, 0, 2), Err(MeshError::EmptyAxis(MeshAxis::Stage)));
    let mesh = MeshShape::new(2, 1, 3).unwrap();
    assert_eq!(
        (
            mesh.extent(MeshAxis::Replica),
            mesh.extent(MeshAxis::Stage),
            mesh.extent(MeshAxis::Slice)
        ),
        (2, 1, 3)
    );
    let coords: Vec<_> = mesh.coords().collect();
    assert_eq!(coords.len(), 6);
    assert!(coords.is_sorted());
    assert_eq!(coords[4], MeshCoord::new(1, 0, 1));
    assert!(coords.iter().all(|&coord| mesh.contains(coord)));
    assert_eq!(
        mesh.check(MeshCoord::new(1, 0, 3)),
        Err(MeshError::CoordOutOfMesh {
            axis: MeshAxis::Slice,
            index: 3,
            extent: 3
        })
    );
    let moved = MeshCoord::ORIGIN.with(MeshAxis::Slice, 2);
    assert_eq!((moved.index(MeshAxis::Replica), moved.index(MeshAxis::Slice)), (0, 2));
    assert_eq!(moved.to_string(), "(replica 0, stage 0, slice 2)");
}

#[test]
fn a_layout_labels_each_mesh_axis() {
    let mesh = MeshShape::new(2, 2, 2).unwrap();
    let hidden = Arc::new(PieceMap::new(12, 4, &[4, 8], &[0, 1, 0], 2).unwrap());
    let home = MeshCoord::new(0, 1, 0);
    assert_eq!(
        MeshLayout::at(mesh, MeshCoord::new(0, 2, 0)),
        Err(MeshError::CoordOutOfMesh {
            axis: MeshAxis::Stage,
            index: 2,
            extent: 2
        })
    );

    let weight = MeshLayout::at(mesh, home)
        .unwrap()
        .across(
            MeshAxis::Slice,
            Spread::Shard {
                tensor_axis: 1,
                pieces: hidden.clone(),
            },
        )
        .unwrap()
        .across(MeshAxis::Replica, Spread::Replica)
        .unwrap();
    assert_eq!(weight.mesh(), mesh);
    assert_eq!(weight.spread(MeshAxis::Replica), Some(&Spread::Replica));
    assert_eq!(weight.pinned(MeshAxis::Stage), Some(1));
    assert_eq!(weight.pinned(MeshAxis::Slice), None);
    assert!(weight.holds(MeshCoord::new(1, 1, 1)));
    assert!(
        !weight.holds(MeshCoord::new(1, 0, 1)),
        "a parameter of one stage does not exist on another"
    );
    assert!(!weight.holds(MeshCoord::new(2, 1, 0)));
    assert_eq!(
        weight.piece_set(MeshAxis::Slice, MeshCoord::new(1, 1, 1)),
        Some(hidden.held_by(1))
    );
    assert_eq!(weight.piece_set(MeshAxis::Slice, MeshCoord::new(1, 0, 1)), None);
    assert_eq!(weight.piece_set(MeshAxis::Replica, home), None);

    let partial = MeshLayout::at(mesh, home)
        .unwrap()
        .across(MeshAxis::Slice, Spread::Partial(ReduceKind::Sum))
        .unwrap();
    assert_eq!(partial.partial_kind(), Some(ReduceKind::Sum));
    assert_eq!(
        partial
            .clone()
            .across(MeshAxis::Replica, Spread::Partial(ReduceKind::WeightedMean)),
        Err(MeshError::MixedReduceKinds)
    );
    let both = partial
        .clone()
        .across(MeshAxis::Replica, Spread::Partial(ReduceKind::Sum))
        .unwrap();
    assert_eq!(both.partial_kind(), Some(ReduceKind::Sum));
    assert_eq!(
        partial
            .across(MeshAxis::Slice, Spread::Partial(ReduceKind::MaxWithIndex))
            .unwrap()
            .partial_kind(),
        Some(ReduceKind::MaxWithIndex),
        "replacing the spread of one axis is not a mix"
    );

    let three = Arc::new(PieceMap::new(12, 4, &[4, 8], &[0, 1, 2], 3).unwrap());
    assert_eq!(
        MeshLayout::at(mesh, home).unwrap().across(
            MeshAxis::Slice,
            Spread::Shard {
                tensor_axis: 0,
                pieces: three
            }
        ),
        Err(MeshError::HolderExtent {
            axis: MeshAxis::Slice,
            map: 3,
            mesh: 2
        })
    );
    assert_eq!(
        weight.clone().across(
            MeshAxis::Replica,
            Spread::Shard {
                tensor_axis: 1,
                pieces: hidden.clone()
            }
        ),
        Err(MeshError::TensorAxisCutTwice { tensor_axis: 1 })
    );
    let again = Spread::Shard {
        tensor_axis: 1,
        pieces: hidden.clone(),
    };
    assert_eq!(
        weight.clone().across(MeshAxis::Slice, again),
        Ok(weight.clone()),
        "an axis may be spread again"
    );
    let batch = Arc::new(PieceMap::new(6, 1, &[3], &[0, 1], 2).unwrap());
    let two_cuts = weight
        .across(
            MeshAxis::Replica,
            Spread::Shard {
                tensor_axis: 0,
                pieces: batch.clone(),
            },
        )
        .unwrap();
    assert_eq!(
        two_cuts.piece_set(MeshAxis::Replica, MeshCoord::new(1, 1, 0)),
        Some(batch.held_by(1))
    );
    assert_eq!(
        two_cuts.piece_set(MeshAxis::Slice, MeshCoord::new(1, 1, 0)),
        Some(hidden.held_by(0))
    );
}

#[test]
fn an_exchange_key_is_a_logical_name() {
    let left = MeshCoord::new(0, 0, 0);
    let right = MeshCoord::new(0, 0, 1);
    let key = ExchangeKey::new(7, 3, left, right);
    assert_eq!(
        (key.pass(), key.entry(), key.sender(), key.receiver()),
        (7, 3, left, right)
    );

    let derived_by_the_receiver = ExchangeKey::new(7, 3, left, right);
    let keys: HashSet<_> = [
        key,
        derived_by_the_receiver,
        ExchangeKey::new(8, 3, left, right),
        ExchangeKey::new(7, 4, left, right),
        ExchangeKey::new(7, 3, right, left),
    ]
    .into_iter()
    .collect();
    assert_eq!(keys.len(), 4);
    assert!(key < ExchangeKey::new(8, 0, left, left), "keys order by pass first");
}

#[test]
fn labels_cross_threads() {
    fn crosses_threads<T: Send + Sync + 'static>() {}
    crosses_threads::<ExchangeKey>();
    crosses_threads::<MeshAxis>();
    crosses_threads::<MeshCoord>();
    crosses_threads::<MeshError>();
    crosses_threads::<MeshLayout>();
    crosses_threads::<MeshShape>();
    crosses_threads::<PieceMap>();
    crosses_threads::<PieceSet>();
    crosses_threads::<ReduceKind>();
    crosses_threads::<Spread>();

    let layout = MeshLayout::world_of_one();
    let moved = std::thread::spawn(move || layout.holds(MeshCoord::ORIGIN))
        .join()
        .unwrap();
    assert!(moved);
}
