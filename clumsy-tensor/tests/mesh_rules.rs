//! The mesh rulebook on bare labels: what composes, what is refused and what flows back.

use std::sync::Arc;

use clumsy_tensor::mesh::{
    Algorithm,
    Cause,
    Lowering,
    MeshAxis,
    MeshCoord,
    MeshError,
    MeshLayout,
    MeshShape,
    OpClass,
    PieceMap,
    ReduceKind,
    Rule,
    Spread,
    Transition,
    TransitionKind,
    ValueLabel,
    adjoint,
    compose,
    declared_cotangent,
};
use clumsy_tensor::{
    DType,
    QuantizedFormat,
    StorageFormat,
};

const SLICE: MeshAxis = MeshAxis::Slice;
const PRODUCT: OpClass = OpClass::MatMul { rhs_transposed: false };
const LINEAR: OpClass = OpClass::MatMul { rhs_transposed: true };

fn slices(count: u32) -> MeshShape {
    MeshShape::new(1, 1, count).unwrap()
}

fn label(layout: MeshLayout, dims: &[usize]) -> ValueLabel {
    ValueLabel {
        layout,
        dims: dims.into(),
        format: StorageFormat::Dense(DType::F32),
    }
}

/// A value on a mesh of two slices, spread along the slice axis.
fn spread(dims: &[usize], spread: Spread) -> ValueLabel {
    let layout = MeshLayout::at(slices(2), MeshCoord::ORIGIN).unwrap();
    label(layout.across(SLICE, spread).unwrap(), dims)
}

/// A value that lives at one slice of a mesh of two.
fn pinned(dims: &[usize], slice: u32) -> ValueLabel {
    label(MeshLayout::at(slices(2), MeshCoord::new(0, 0, slice)).unwrap(), dims)
}

fn replica(dims: &[usize]) -> ValueLabel {
    spread(dims, Spread::Replica)
}

fn partial(dims: &[usize]) -> ValueLabel {
    spread(dims, sum())
}

fn sum() -> Spread {
    Spread::Partial(ReduceKind::Sum)
}

fn halves(extent: usize) -> Arc<PieceMap> {
    Arc::new(PieceMap::new(extent, 1, &[extent / 2], &[0, 1], 2).unwrap())
}

fn shard(tensor_axis: usize, pieces: &Arc<PieceMap>) -> Spread {
    Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    }
}

fn refused(class: &OpClass, operands: &[&ValueLabel]) -> Cause {
    let refusal = compose(class, operands).unwrap_err();
    assert_eq!(refusal.at, None);
    assert_eq!(adjoint(class, operands).unwrap_err(), refusal);
    refusal.cause
}

fn illegal(rule: Rule, operand: usize, lowering: Lowering) -> Cause {
    Cause::Illegal {
        rule,
        operand,
        axis: SLICE,
        lowering,
    }
}

fn before(operand: usize, transition: TransitionKind) -> Lowering {
    Lowering::Before { operand, transition }
}

/// The result's spread along the slice axis and the spread of each cotangent sent back.
fn slice_spreads(class: &OpClass, operands: &[&ValueLabel]) -> (Spread, Vec<Spread>) {
    let along = |layout: &MeshLayout| layout.spread(SLICE).expect("spread along the slice axis").clone();
    let result = compose(class, operands).unwrap();
    let back = adjoint(class, operands).unwrap();
    (along(&result.layout), back.iter().map(along).collect())
}

#[test]
fn the_three_refusals_name_the_missing_reduction() {
    let contributions = partial(&[4, 8]);
    let bias = replica(&[8]);
    let reduce = before(0, TransitionKind::AllReduce);
    assert_eq!(
        refused(&OpClass::Elementwise, &[&contributions]),
        illegal(Rule::NonlinearOnPartial, 0, reduce)
    );
    assert_eq!(
        refused(&OpClass::Add, &[&contributions, &bias]),
        illegal(Rule::BiasOnContribution, 1, reduce)
    );
    assert_eq!(
        refused(&OpClass::Add, &[&bias, &contributions]),
        illegal(Rule::BiasOnContribution, 0, before(1, TransitionKind::AllReduce))
    );
    assert_eq!(
        refused(&OpClass::Mul, &[&contributions, &contributions]),
        illegal(Rule::ProductOfPartials, 1, reduce)
    );
    assert_eq!(
        refused(&PRODUCT, &[&contributions, &partial(&[8, 8])]),
        illegal(Rule::ProductOfPartials, 1, reduce)
    );

    // The step each refusal names makes the operation legal.
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });
    let whole = compose(&all_reduce, &[&contributions]).unwrap();
    assert_eq!(whole.layout.spread(SLICE), Some(&Spread::Replica));
    assert_eq!(whole.dims, contributions.dims);
    for (class, operands) in [
        (OpClass::Elementwise, vec![&whole]),
        (OpClass::Add, vec![&whole, &bias]),
        (OpClass::Mul, vec![&whole, &whole]),
    ] {
        let result = compose(&class, &operands).unwrap();
        assert_eq!(result.layout.spread(SLICE), Some(&Spread::Replica));
    }
}

#[test]
fn a_linear_operation_on_a_partial_gives_a_partial() {
    let contributions = partial(&[4, 8]);
    let whole = replica(&[4, 8]);
    let square = replica(&[8, 8]);
    for (class, operands, cotangents) in [
        (
            OpClass::Add,
            [&contributions, &contributions],
            [Spread::Replica, Spread::Replica],
        ),
        (OpClass::Mul, [&contributions, &whole], [Spread::Replica, sum()]),
        (OpClass::Mul, [&whole, &contributions], [sum(), Spread::Replica]),
        (PRODUCT, [&contributions, &square], [Spread::Replica, sum()]),
        (PRODUCT, [&whole, &partial(&[8, 8])], [sum(), Spread::Replica]),
        (LINEAR, [&contributions, &square], [Spread::Replica, sum()]),
    ] {
        let (result, back) = slice_spreads(&class, &operands);
        assert_eq!(result, sum(), "{class:?}");
        assert_eq!(back, cotangents, "{class:?}");
    }
    // The cotangent of a partial is the cotangent of its sum, at every coordinate.
    let cotangent = declared_cotangent(&contributions.layout).unwrap();
    assert_eq!(cotangent, whole.layout);
}

#[test]
fn shards_agree_on_their_pieces_not_on_the_granule() {
    let pieces = halves(8);
    let coarse = Arc::new(PieceMap::new(8, 4, &[4], &[0, 1], 2).unwrap());
    let swapped = Arc::new(PieceMap::new(8, 1, &[4], &[1, 0], 2).unwrap());
    let sharded = spread(&[4, 8], shard(1, &pieces));

    let (result, back) = slice_spreads(&OpClass::Add, &[&sharded, &spread(&[4, 8], shard(1, &coarse))]);
    assert_eq!(result, shard(1, &pieces));
    assert_eq!(back, [shard(1, &pieces), shard(1, &coarse)]);
    assert_eq!(declared_cotangent(&sharded.layout).unwrap(), sharded.layout);
    assert_eq!(
        refused(&OpClass::Add, &[&sharded, &spread(&[4, 8], shard(1, &swapped))]),
        illegal(Rule::SpreadsDisagree, 1, Lowering::Missing(Algorithm::Reshard))
    );

    // Broadcasting aligns tensor axes from the end, and the result takes the longer shape.
    let vector = spread(&[8], shard(0, &pieces));
    let (result, back) = slice_spreads(&OpClass::Mul, &[&vector, &sharded]);
    assert_eq!(result, shard(1, &pieces));
    assert_eq!(back, [shard(0, &pieces), shard(1, &pieces)]);
    assert_eq!(
        refused(
            &OpClass::Mul,
            &[&spread(&[8, 8], shard(0, &pieces)), &spread(&[8, 8], shard(1, &pieces))]
        ),
        illegal(Rule::SpreadsDisagree, 1, Lowering::Missing(Algorithm::Reshard))
    );

    // A replica that broadcasts over the sharded axis gets a partial cotangent.
    let (result, back) = slice_spreads(&OpClass::Mul, &[&sharded, &replica(&[4, 1])]);
    assert_eq!(result, shard(1, &pieces));
    assert_eq!(back, [shard(1, &pieces), sum()]);
    let (_, back) = slice_spreads(&OpClass::Add, &[&replica(&[]), &sharded]);
    assert_eq!(back, [sum(), shard(1, &pieces)]);

    // One that covers it must become a shard first.
    let covering = replica(&[4, 8]);
    assert_eq!(
        refused(&OpClass::Mul, &[&sharded, &covering]),
        illegal(Rule::SpreadsDisagree, 1, before(1, TransitionKind::TakeShard))
    );
    let take = OpClass::Transition(Transition::TakeShard {
        axis: SLICE,
        tensor_axis: 1,
        pieces: pieces.clone(),
    });
    let taken = compose(&take, &[&covering]).unwrap();
    compose(&OpClass::Mul, &[&sharded, &taken]).unwrap();

    // A partial meets a shard only after it is reduced onto the same pieces.
    assert_eq!(
        refused(&OpClass::Mul, &[&partial(&[4, 8]), &sharded]),
        illegal(Rule::SpreadsDisagree, 1, before(0, TransitionKind::ReduceScatter))
    );
    assert_eq!(
        refused(&OpClass::Add, &[&sharded, &partial(&[4, 8])]),
        illegal(Rule::BiasOnContribution, 0, before(1, TransitionKind::AllReduce))
    );
}

#[test]
fn a_matrix_product_follows_its_shards() {
    let inner = halves(6);
    let input = replica(&[3, 4]);
    let up = spread(&[6, 4], shard(0, &inner));
    let down = spread(&[4, 6], shard(1, &inner));
    let hidden = spread(&[3, 6], shard(1, &inner));

    // A replica times output-sharded weights: each coordinate has its columns of the result.
    let result = compose(&LINEAR, &[&input, &up]).unwrap();
    assert_eq!(result, hidden);
    assert_eq!(slice_spreads(&LINEAR, &[&input, &up]).1, [sum(), shard(0, &inner)]);
    let (result, back) = slice_spreads(&PRODUCT, &[&input, &spread(&[4, 6], shard(1, &inner))]);
    assert_eq!(result, shard(1, &inner));
    assert_eq!(back, [sum(), shard(1, &inner)]);

    // Both operands sharded along the contracted axis: each coordinate has one term.
    let result = compose(&LINEAR, &[&hidden, &down]).unwrap();
    assert_eq!(result, partial(&[3, 4]));
    assert_eq!(
        slice_spreads(&LINEAR, &[&hidden, &down]).1,
        [shard(1, &inner), shard(1, &inner)]
    );

    // Sharded rows pass through a replicated weight.
    let rows = spread(&[6, 4], shard(0, &inner));
    let result = compose(&LINEAR, &[&rows, &replica(&[5, 4])]).unwrap();
    assert_eq!(result, spread(&[6, 5], shard(0, &inner)));
    assert_eq!(
        slice_spreads(&LINEAR, &[&rows, &replica(&[5, 4])]).1,
        [shard(0, &inner), sum()]
    );

    let take = TransitionKind::TakeShard;
    assert_eq!(
        refused(&LINEAR, &[&hidden, &replica(&[4, 6])]),
        illegal(Rule::SpreadsDisagree, 1, before(1, take))
    );
    assert_eq!(
        refused(&LINEAR, &[&replica(&[3, 6]), &down]),
        illegal(Rule::SpreadsDisagree, 0, before(0, take))
    );
    assert_eq!(
        refused(&LINEAR, &[&rows, &up]),
        illegal(
            Rule::SpreadsDisagree,
            1,
            Lowering::Missing(Algorithm::DistributedMatMul)
        )
    );

    // Shards along a batch axis pass through an operand with no entries along it: each
    // coordinate computes its own batch entries.
    let batch = spread(&[6, 3, 4], shard(0, &inner));
    for weight in [replica(&[5, 4]), replica(&[1, 5, 4])] {
        let result = compose(&LINEAR, &[&batch, &weight]).unwrap();
        assert_eq!(result, spread(&[6, 3, 5], shard(0, &inner)));
        assert_eq!(slice_spreads(&LINEAR, &[&batch, &weight]).1, [shard(0, &inner), sum()]);
    }
    let stacked = spread(&[2, 6, 3, 4], shard(1, &inner));
    let result = compose(&PRODUCT, &[&stacked, &replica(&[2, 1, 4, 5])]).unwrap();
    assert_eq!(result, spread(&[2, 6, 3, 5], shard(1, &inner)));
    let result = compose(&PRODUCT, &[&replica(&[3, 4]), &spread(&[6, 4, 5], shard(0, &inner))]).unwrap();
    assert_eq!(result, spread(&[6, 3, 5], shard(0, &inner)));
    assert_eq!(
        slice_spreads(&PRODUCT, &[&replica(&[3, 4]), &spread(&[6, 4, 5], shard(0, &inner))]).1,
        [sum(), shard(0, &inner)]
    );
    // An operand that holds every batch entry beside a shard of them does not.
    for class in [
        (&LINEAR, [&batch, &replica(&[6, 5, 4])], 0),
        (
            &PRODUCT,
            [&replica(&[6, 3, 4]), &spread(&[6, 4, 5], shard(0, &inner))],
            1,
        ),
    ] {
        let (class, operands, operand) = class;
        assert_eq!(
            refused(class, &operands),
            illegal(
                Rule::SpreadsDisagree,
                operand,
                Lowering::Missing(Algorithm::DistributedMatMul)
            )
        );
    }
    assert_eq!(
        refused(&LINEAR, &[&partial(&[3, 6]), &down]),
        illegal(Rule::SpreadsDisagree, 1, before(0, TransitionKind::AllReduce))
    );
    assert_eq!(
        refused(&LINEAR, &[&input, &replica(&[6, 5])]),
        Cause::Shape { operand: 1 }
    );
    assert_eq!(refused(&LINEAR, &[&replica(&[4]), &up]), Cause::Shape { operand: 0 });
}

#[test]
fn each_transition_consumes_one_spread() {
    let pieces = halves(8);
    let dims = [4, 8];
    let contributions = partial(&dims);
    let sharded = spread(&dims, shard(1, &pieces));
    let whole = replica(&dims);
    let rooted = pinned(&dims, 1);

    let all_reduce = Transition::AllReduce { axis: SLICE };
    let all_gather = Transition::AllGather { axis: SLICE };
    let reduce_scatter = Transition::ReduceScatter {
        axis: SLICE,
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    let take_shard = Transition::TakeShard {
        axis: SLICE,
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    let broadcast = Transition::BroadcastFrom { axis: SLICE, root: 1 };

    for (transition, source, result, cotangent) in [
        (&all_reduce, &contributions, &whole, &whole),
        (&all_gather, &sharded, &whole, &sharded),
        (&reduce_scatter, &contributions, &sharded, &sharded),
        (&take_shard, &whole, &sharded, &sharded),
        (&broadcast, &rooted, &whole, &rooted),
    ] {
        let class = OpClass::Transition(transition.clone());
        assert_eq!(&compose(&class, &[source]).unwrap(), result, "{transition:?}");
        let back = adjoint(&class, &[source]).unwrap();
        assert_eq!((back.len(), &back[0]), (1, &cotangent.layout), "{transition:?}");
        assert_eq!(transition.axis(), SLICE);
        assert_eq!(transition.exchanges(), transition.kind() != TransitionKind::TakeShard);
    }

    for (transition, source) in [
        (&all_reduce, &whole),
        (&all_reduce, &sharded),
        (&all_gather, &whole),
        (&reduce_scatter, &sharded),
        (&take_shard, &sharded),
        (&take_shard, &contributions),
        (&broadcast, &whole),
        (&broadcast, &pinned(&dims, 0)),
    ] {
        let wrong = Cause::WrongSource {
            transition: transition.kind(),
            axis: SLICE,
        };
        assert_eq!(refused(&OpClass::Transition(transition.clone()), &[source]), wrong);
    }

    // I32 has addition. Scale codes can move but not be summed. An encoded value is decoded first.
    for (transition, source) in [
        (&all_reduce, &contributions),
        (&all_gather, &sharded),
        (&reduce_scatter, &contributions),
        (&take_shard, &whole),
        (&broadcast, &rooted),
    ] {
        let class = OpClass::Transition(transition.clone());
        let mut source = source.clone();
        source.format = StorageFormat::Dense(DType::I32);
        assert_eq!(compose(&class, &[&source]).unwrap().format, source.format);
        source.format = StorageFormat::Dense(DType::F8E8M0FNU);
        if matches!(
            transition,
            Transition::AllReduce { .. } | Transition::ReduceScatter { .. }
        ) {
            assert_eq!(refused(&class, &[&source]), Cause::Format { operand: 0 });
        } else {
            assert_eq!(compose(&class, &[&source]).unwrap().format, source.format);
        }
        source.format = StorageFormat::Encoded(QuantizedFormat::ScaledF8E4M3FN);
        assert_eq!(refused(&class, &[&source]), Cause::Format { operand: 0 });
    }

    // A piece map must cut the tensor axis it is given.
    let short = Transition::TakeShard {
        axis: SLICE,
        tensor_axis: 0,
        pieces,
    };
    assert_eq!(
        refused(&OpClass::Transition(short), &[&whole]),
        Cause::Shape { operand: 0 }
    );
}

#[test]
fn values_at_different_indices_do_not_meet() {
    let dims = [4, 8];
    let first = pinned(&dims, 0);
    let second = pinned(&dims, 1);

    let together = compose(&OpClass::Add, &[&second, &pinned(&dims, 1)]).unwrap();
    assert_eq!(together, second);

    // A replica meets a pinned value at its index only, and its cotangent exists only there.
    for operands in [[&second, &replica(&dims)], [&replica(&dims), &second]] {
        assert_eq!(compose(&OpClass::Mul, &operands).unwrap(), second);
        let back = adjoint(&OpClass::Mul, &operands).unwrap();
        assert_eq!(back[..], [second.layout.clone(), second.layout.clone()]);
    }

    let differ = |operand, transition| illegal(Rule::SubmeshesDiffer, operand, before(operand, transition));
    assert_eq!(
        refused(&OpClass::Add, &[&first, &second]),
        differ(1, TransitionKind::BroadcastFrom)
    );
    assert_eq!(
        refused(&OpClass::Mul, &[&second, &spread(&dims, shard(1, &halves(8)))]),
        differ(1, TransitionKind::AllGather)
    );
    assert_eq!(
        refused(&PRODUCT, &[&partial(&[4, 4]), &second]),
        differ(0, TransitionKind::AllReduce)
    );
}

#[test]
fn a_world_of_one_follows_the_same_rules() {
    let dims = [4, 8];
    let one = slices(1);
    assert_eq!(one, MeshShape::ONE);
    let across = |spread: Spread| {
        let layout = MeshLayout::at(one, MeshCoord::ORIGIN).unwrap();
        label(layout.across(SLICE, spread).unwrap(), &dims)
    };
    let whole = label(MeshLayout::world_of_one(), &dims);

    // The only index of an axis reads as a replica, and the result sits like operand 0.
    assert_eq!(
        compose(&OpClass::Add, &[&whole, &across(Spread::Replica)]).unwrap(),
        whole
    );
    assert_eq!(
        compose(&OpClass::Add, &[&across(Spread::Replica), &whole]).unwrap(),
        across(Spread::Replica)
    );

    // A partial over one coordinate is still a partial.
    let contribution = across(sum());
    assert_eq!(
        refused(&OpClass::Elementwise, &[&contribution]),
        illegal(Rule::NonlinearOnPartial, 0, before(0, TransitionKind::AllReduce))
    );
    assert_eq!(
        refused(&OpClass::Add, &[&contribution, &whole]),
        illegal(Rule::BiasOnContribution, 1, before(0, TransitionKind::AllReduce))
    );
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });
    assert_eq!(compose(&all_reduce, &[&contribution]).unwrap(), across(Spread::Replica));

    // A shard over one coordinate keeps its map.
    let pieces = Arc::new(PieceMap::whole(8));
    let take = OpClass::Transition(Transition::TakeShard {
        axis: SLICE,
        tensor_axis: 1,
        pieces: pieces.clone(),
    });
    let sharded = compose(&take, &[&whole]).unwrap();
    assert_eq!(sharded, across(shard(1, &pieces)));
    assert_eq!(
        refused(&OpClass::Mul, &[&sharded, &whole]),
        illegal(Rule::SpreadsDisagree, 1, before(1, TransitionKind::TakeShard))
    );
}

#[test]
fn labels_must_fit_together() {
    let dims = [4, 8];
    let whole = replica(&dims);

    let mut half = whole.clone();
    half.format = StorageFormat::Dense(DType::BF16);
    assert_eq!(refused(&OpClass::Add, &[&whole, &half]), Cause::Format { operand: 1 });

    let elsewhere = label(
        MeshLayout::at(slices(3), MeshCoord::ORIGIN)
            .unwrap()
            .across(SLICE, Spread::Replica)
            .unwrap(),
        &dims,
    );
    assert_eq!(
        refused(&OpClass::Add, &[&whole, &elsewhere]),
        Cause::Mesh { operand: 1 }
    );

    assert_eq!(refused(&OpClass::Add, &[&whole]), Cause::Operands { expected: 2 });
    assert_eq!(
        refused(&OpClass::Elementwise, &[&whole, &whole]),
        Cause::Operands { expected: 1 }
    );
    assert_eq!(
        refused(&OpClass::Add, &[&whole, &replica(&[4, 7])]),
        Cause::Shape { operand: 1 }
    );

    // The piece map of a label must cut the tensor axis it names.
    let misfit = spread(&dims, shard(0, &halves(8)));
    assert_eq!(refused(&OpClass::Elementwise, &[&misfit]), Cause::Shape { operand: 0 });
}

#[test]
fn each_mesh_axis_keeps_its_own_spread() {
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let dims = [4, 8];
    let rows = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let columns = halves(8);
    let on = |replica: Spread, slice: Spread| {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(MeshAxis::Replica, replica).unwrap();
        label(layout.across(SLICE, slice).unwrap(), &dims)
    };
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });

    // A transition leaves the other axes alone, and a partial there still gets the cotangent
    // of its sum back.
    let twice = on(sum(), sum());
    assert_eq!(compose(&all_reduce, &[&twice]).unwrap(), on(sum(), Spread::Replica));
    assert_eq!(
        *adjoint(&all_reduce, &[&twice]).unwrap(),
        [on(Spread::Replica, Spread::Replica).layout]
    );
    let sharded = on(shard(0, &rows), sum());
    assert_eq!(
        compose(&all_reduce, &[&sharded]).unwrap(),
        on(shard(0, &rows), Spread::Replica)
    );
    assert_eq!(
        *adjoint(&all_reduce, &[&sharded]).unwrap(),
        [on(shard(0, &rows), Spread::Replica).layout]
    );

    // Different tensor axes may be cut along different mesh axes, the same one may not.
    let scatter = |tensor_axis, pieces: &Arc<PieceMap>| {
        OpClass::Transition(Transition::ReduceScatter {
            axis: SLICE,
            tensor_axis,
            pieces: pieces.clone(),
        })
    };
    assert_eq!(
        compose(&scatter(1, &columns), &[&sharded]).unwrap(),
        on(shard(0, &rows), shard(1, &columns))
    );
    assert_eq!(
        refused(&scatter(0, &rows), &[&sharded]),
        Cause::Label(MeshError::TensorAxisCutTwice { tensor_axis: 0 })
    );
}

fn squares(axes: &[usize]) -> OpClass {
    OpClass::SumSquares { axes: axes.into() }
}

fn squared() -> Spread {
    Spread::Partial(ReduceKind::SumOfSquares)
}

#[test]
fn a_sum_of_squares_is_a_partial_where_its_axis_is_sharded() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    assert_eq!(&compose(&squares(&[1]), &[&sharded]).unwrap().dims[..], [4, 1]);
    // Each coordinate sends twice its own pieces back.
    let (result, back) = slice_spreads(&squares(&[1]), &[&sharded]);
    assert_eq!(result, squared());
    assert_eq!(back, [shard(1, &columns)]);
    // A shard of an axis the sum keeps stays one.
    let (result, back) = slice_spreads(&squares(&[0]), &[&sharded]);
    assert_eq!(result, shard(1, &columns));
    assert_eq!(back, [shard(1, &columns)]);
}

#[test]
fn a_sum_of_squares_refuses_what_it_cannot_sum() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    // Squaring contributions is not linear.
    assert_eq!(
        refused(&squares(&[1]), &[&partial(&[4, 8])]),
        illegal(Rule::NonlinearOnPartial, 0, before(0, TransitionKind::AllReduce)),
    );
    // The axes are named once each, in ascending order, inside the rank.
    for axes in [&[][..], &[1, 0], &[1, 1], &[2]] {
        assert_eq!(refused(&squares(axes), &[&sharded]), Cause::Shape { operand: 0 });
    }
    let half = ValueLabel {
        format: StorageFormat::Dense(DType::BF16),
        ..sharded.clone()
    };
    assert_eq!(refused(&squares(&[1]), &[&half]), Cause::Format { operand: 0 });

    // One reduction sums along one mesh axis.
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let rows = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
    let layout = layout.across(MeshAxis::Replica, shard(0, &rows)).unwrap();
    let both = label(layout.across(SLICE, shard(1, &columns)).unwrap(), &[4, 8]);
    assert_eq!(
        refused(&squares(&[0, 1]), &[&both]),
        illegal(Rule::UnsupportedCut, 0, before(0, TransitionKind::AllGather)),
    );
}

#[test]
fn a_partial_keeps_its_kind_and_adds_to_its_own() {
    let squares = spread(&[4, 8], squared());
    let (result, _) = slice_spreads(&OpClass::Add, &[&squares, &squares]);
    assert_eq!(result, squared());
    let (result, _) = slice_spreads(&OpClass::Mul, &[&squares, &replica(&[4, 8])]);
    assert_eq!(result, squared());
    // The shares of a cotangent add up, whatever the kind of the result.
    let (result, back) = slice_spreads(&LINEAR, &[&squares, &replica(&[2, 8])]);
    assert_eq!(result, squared());
    assert_eq!(back, [Spread::Replica, sum()]);
    assert_eq!(
        refused(&OpClass::Add, &[&partial(&[4, 8]), &squares]),
        illegal(Rule::KindsDisagree, 1, before(0, TransitionKind::AllReduce)),
    );
}

fn weighted(axes: &[usize]) -> OpClass {
    OpClass::WeightedSum { axes: axes.into() }
}

fn mean() -> Spread {
    Spread::Partial(ReduceKind::WeightedMean)
}

#[test]
fn a_weighted_mean_is_a_pair_until_its_reduction_divides() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    let pair = compose(&weighted(&[1]), &[&sharded, &sharded]).unwrap();
    assert_eq!(&pair.dims[..], [4, 1, 2]);
    let (result, back) = slice_spreads(&weighted(&[1]), &[&sharded, &sharded]);
    assert_eq!(result, mean());
    assert_eq!(back, [shard(1, &columns), shard(1, &columns)]);
    // A shard of an axis the mean keeps stays one.
    let (result, _) = slice_spreads(&weighted(&[0]), &[&sharded, &sharded]);
    assert_eq!(result, shard(1, &columns));

    // The reduction keeps the pair, and the quotient takes its axis away.
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });
    let reduced = compose(&all_reduce, &[&pair]).unwrap();
    assert_eq!(reduced, replica(&[4, 1, 2]));
    assert_eq!(compose(&OpClass::PairQuotient, &[&reduced]).unwrap(), replica(&[4, 1]));
    let rows = halves(4);
    let scatter = |tensor_axis| {
        OpClass::Transition(Transition::ReduceScatter {
            axis: SLICE,
            tensor_axis,
            pieces: if tensor_axis == 0 { rows.clone() } else { halves(2) },
        })
    };
    let scattered = compose(&scatter(0), &[&pair]).unwrap();
    assert_eq!(scattered, spread(&[4, 1, 2], shard(0, &rows)));
    assert_eq!(
        compose(&OpClass::PairQuotient, &[&scattered]).unwrap(),
        spread(&[4, 1], shard(0, &rows))
    );
    // The pair axis is not one of the mean's own.
    assert_eq!(refused(&scatter(2), &[&pair]), Cause::Shape { operand: 0 });
}

#[test]
fn a_weighted_mean_refuses_what_it_cannot_weigh() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    let whole = replica(&[4, 8]);
    // A coordinate weighs the pieces it holds, so the weights are cut like the value.
    assert_eq!(
        refused(&weighted(&[1]), &[&sharded, &whole]),
        illegal(Rule::SpreadsDisagree, 1, before(1, TransitionKind::TakeShard)),
    );
    assert_eq!(
        refused(&weighted(&[1]), &[&whole, &sharded]),
        illegal(Rule::SpreadsDisagree, 0, before(0, TransitionKind::TakeShard)),
    );
    let narrow = spread(&[4, 1], Spread::Replica);
    assert_eq!(
        refused(&weighted(&[1]), &[&sharded, &narrow]),
        Cause::Shape { operand: 1 }
    );
    let half = ValueLabel {
        format: StorageFormat::Dense(DType::BF16),
        ..sharded.clone()
    };
    assert_eq!(refused(&weighted(&[1]), &[&half, &half]), Cause::Format { operand: 0 });

    // One reduction sums along one mesh axis. Gathering the value and then its weights along
    // the second leaves the mean to the first.
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let rows = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let on = |slice: Spread| {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(MeshAxis::Replica, shard(0, &rows)).unwrap();
        label(layout.across(SLICE, slice).unwrap(), &[4, 8])
    };
    let (both, gathered) = (on(shard(1, &columns)), on(Spread::Replica));
    let gather = |operand| {
        illegal(
            Rule::UnsupportedCut,
            operand,
            before(operand, TransitionKind::AllGather),
        )
    };
    assert_eq!(refused(&weighted(&[0, 1]), &[&both, &both]), gather(0));
    assert_eq!(refused(&weighted(&[0, 1]), &[&gathered, &both]), gather(1));
    let pair = compose(&weighted(&[0, 1]), &[&gathered, &gathered]).unwrap();
    assert_eq!(pair.layout.spread(MeshAxis::Replica), Some(&mean()));
    assert_eq!(pair.layout.spread(SLICE), Some(&Spread::Replica));

    // Contributions are reduced before they are weighed or weigh anything. Whole weights
    // beside them would be counted once for each coordinate.
    let shares = partial(&[4, 8]);
    let reduce = |rule, operand, contribution| illegal(rule, operand, before(contribution, TransitionKind::AllReduce));
    assert_eq!(
        refused(&weighted(&[1]), &[&shares, &whole]),
        reduce(Rule::BiasOnContribution, 1, 0),
    );
    assert_eq!(
        refused(&weighted(&[1]), &[&whole, &shares]),
        reduce(Rule::SpreadsDisagree, 1, 1),
    );
    assert_eq!(
        refused(&weighted(&[1]), &[&shares, &sharded]),
        reduce(Rule::SpreadsDisagree, 0, 0),
    );
    assert_eq!(
        refused(&weighted(&[1]), &[&shares, &shares]),
        reduce(Rule::ProductOfPartials, 1, 0),
    );

    // No arithmetic takes a mean that has not happened yet.
    let pair = spread(&[4, 1, 2], mean());
    let reduce = |operand| {
        illegal(
            Rule::KindPassesNothing,
            operand,
            before(operand, TransitionKind::AllReduce),
        )
    };
    assert_eq!(refused(&OpClass::Add, &[&pair, &pair]), reduce(0));
    assert_eq!(refused(&OpClass::Mul, &[&replica(&[4, 1, 2]), &pair]), reduce(1));
    assert_eq!(refused(&LINEAR, &[&pair, &replica(&[3, 2])]), reduce(0));
    assert_eq!(refused(&OpClass::PairQuotient, &[&pair]), reduce(0));

    // A quotient needs both halves of a pair where it divides.
    assert_eq!(
        refused(&OpClass::PairQuotient, &[&replica(&[4, 3])]),
        Cause::Shape { operand: 0 }
    );
    let cut = spread(&[4, 2], shard(1, &halves(2)));
    assert_eq!(
        refused(&OpClass::PairQuotient, &[&cut]),
        illegal(Rule::UnsupportedCut, 0, before(0, TransitionKind::AllGather)),
    );
}

fn maximum() -> Spread {
    Spread::Partial(ReduceKind::MaxWithIndex)
}

fn as_index(label: &ValueLabel) -> ValueLabel {
    ValueLabel {
        format: StorageFormat::Dense(DType::U32),
        ..label.clone()
    }
}

#[test]
fn a_maximum_is_a_candidate_until_every_one_is_collected() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    let candidate = compose(&OpClass::MaxCandidate { axis: 1 }, &[&sharded]).unwrap();
    assert_eq!(candidate, spread(&[4, 1, 1], maximum()));
    let place = compose(&OpClass::IndexCandidate { axis: 1 }, &[&sharded]).unwrap();
    assert_eq!(place, as_index(&candidate));
    // An index has no cotangent.
    assert_eq!(place.cotangent(), None);
    // A shard of another axis stays one.
    let (result, _) = slice_spreads(&OpClass::MaxCandidate { axis: 0 }, &[&sharded]);
    assert_eq!(result, shard(1, &columns));

    // An all-reduce lays the candidates of both slices side by side, each coordinate keeps the
    // cotangent of its own, and the choice takes their axis away.
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });
    let collected = compose(&all_reduce, &[&candidate]).unwrap();
    assert_eq!(collected, replica(&[4, 1, 2]));
    let (_, back) = slice_spreads(&all_reduce, &[&candidate]);
    assert_eq!(back, [Spread::Replica]);
    let places = compose(&all_reduce, &[&place]).unwrap();
    assert_eq!(places, as_index(&collected));
    let chosen = [&collected, &places];
    assert_eq!(compose(&OpClass::MaxOfCandidates, &chosen).unwrap(), replica(&[4, 1]));
    assert_eq!(
        compose(&OpClass::IndexOfCandidates, &chosen).unwrap(),
        as_index(&replica(&[4, 1]))
    );
}

#[test]
fn a_maximum_refuses_what_it_cannot_choose_among() {
    let columns = halves(8);
    let sharded = spread(&[4, 8], shard(1, &columns));
    let candidate = OpClass::MaxCandidate { axis: 1 };
    // The axis is one of the value's and has an element to select.
    assert_eq!(
        refused(&OpClass::MaxCandidate { axis: 2 }, &[&sharded]),
        Cause::Shape { operand: 0 }
    );
    assert_eq!(refused(&candidate, &[&replica(&[4, 0])]), Cause::Shape { operand: 0 });
    assert_eq!(
        refused(&candidate, &[&as_index(&sharded)]),
        Cause::Format { operand: 0 }
    );
    let half = ValueLabel {
        format: StorageFormat::Dense(DType::BF16),
        ..sharded.clone()
    };
    assert_eq!(compose(&candidate, &[&half]).unwrap().format, half.format);

    // A candidate is no part of a maximum: no arithmetic takes it, and it is not scattered.
    let candidates = spread(&[4, 1, 1], maximum());
    let reduce = |operand| {
        illegal(
            Rule::KindPassesNothing,
            operand,
            before(operand, TransitionKind::AllReduce),
        )
    };
    assert_eq!(refused(&OpClass::Add, &[&candidates, &candidates]), reduce(0));
    assert_eq!(refused(&OpClass::Elementwise, &[&candidates]), reduce(0));
    let scatter = OpClass::Transition(Transition::ReduceScatter {
        axis: SLICE,
        tensor_axis: 0,
        pieces: halves(4),
    });
    assert_eq!(refused(&scatter, &[&candidates]), reduce(0));

    // The choice takes candidates and their U32 indices, of one shape.
    let collected = replica(&[4, 1, 2]);
    assert_eq!(
        refused(&OpClass::MaxOfCandidates, &[&collected, &collected]),
        Cause::Format { operand: 1 }
    );
    let short = as_index(&replica(&[4, 1, 1]));
    assert_eq!(
        refused(&OpClass::MaxOfCandidates, &[&collected, &short]),
        Cause::Shape { operand: 1 }
    );

    // Each coordinate brings one candidate to the collection.
    let all_reduce = OpClass::Transition(Transition::AllReduce { axis: SLICE });
    assert_eq!(
        refused(&all_reduce, &[&spread(&[4, 1, 2], maximum())]),
        Cause::Shape { operand: 0 }
    );
    // A coordinate needs every candidate to choose, and a choice is not linear in them.
    let cut = spread(&[4, 1, 2], shard(2, &halves(2)));
    assert_eq!(
        refused(&OpClass::MaxOfCandidates, &[&cut, &as_index(&cut)]),
        illegal(Rule::UnsupportedCut, 0, before(0, TransitionKind::AllGather)),
    );
    let shares = partial(&[4, 1, 2]);
    assert_eq!(
        refused(&OpClass::IndexOfCandidates, &[&shares, &as_index(&collected)]),
        illegal(Rule::NonlinearOnPartial, 0, before(0, TransitionKind::AllReduce)),
    );

    // An index is handed on as it is: arithmetic takes element types that have a cotangent.
    let index = as_index(&replica(&[4, 1]));
    assert_eq!(refused(&OpClass::Elementwise, &[&index]), Cause::Format { operand: 0 });
    assert_eq!(refused(&OpClass::Add, &[&index, &index]), Cause::Format { operand: 0 });
    assert_eq!(refused(&OpClass::Mul, &[&index, &index]), Cause::Format { operand: 0 });
    let gather = OpClass::Transition(Transition::AllGather { axis: SLICE });
    let cut = as_index(&spread(&[4, 8], shard(1, &columns)));
    assert_eq!(compose(&gather, &[&cut]).unwrap(), as_index(&replica(&[4, 8])));
}
