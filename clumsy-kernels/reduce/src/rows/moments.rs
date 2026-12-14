//! Shared one-pass Welford recurrence and physical-row statistics.
use crate::row_execution::{
    Row,
    Value,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    FusedMulAdd,
    IeeeFloat,
    memory::MemoryValue,
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
    },
};
use core::ops::{
    Add,
    Div,
    Mul,
    Sub,
};

type State<T> = (T, T, T);

#[inline(always)]
pub(super) fn combine<T>(a: State<T>, b: State<T>) -> State<T>
where
    T: IeeeFloat + PartialEq + FusedMulAdd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    if a.2 == T::ZERO {
        return b;
    }
    if b.2 == T::ZERO {
        return a;
    }
    let count = a.2 + b.2;
    let delta = b.0 - a.0;
    let ratio = b.2 / count;
    (
        delta.mul_add_full(ratio, a.0),
        (delta * delta * a.2).mul_add_full(ratio, a.1 + b.1),
        count,
    )
}

#[inline(always)]
pub(super) fn update<T>(state: State<T>, x: T, count: T) -> State<T>
where
    T: IeeeFloat + FusedMulAdd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let delta = x - state.0;
    let mean = state.0 + delta / count;
    (mean, delta.mul_add_full(x - mean, state.1), count)
}

#[inline(always)]
unsafe fn shuffle<T: ShuffleValue>(value: Value<State<T>>, offset: u32, broadcast: bool) -> Value<State<T>> {
    let members = Value::full_mask();
    let offset = Value::splat(offset);
    let lane = #[inline(always)]
    |value: Value<T>| {
        if broadcast {
            value.shuffle::<{ DEFAULT_LANES as u32 }>(members, offset)
        } else {
            value.shuffle_down::<{ DEFAULT_LANES as u32 }>(members, offset)
        }
    };
    lane(value.map(
        #[inline(always)]
        |v| v.0,
    ))
    .zip(
        lane(value.map(
            #[inline(always)]
            |v| v.1,
        )),
        #[inline(always)]
        |a, b| (a, b),
    )
    .zip(
        lane(value.map(
            #[inline(always)]
            |v| v.2,
        )),
        #[inline(always)]
        |(a, b), c| (a, b, c),
    )
}

/// # Safety
/// The complete physical row subgroup participates and `load` covers `cols` values,
/// where `cols` is nonzero. Lane-local callbacks contain no collectives.
#[inline(always)]
pub(super) unsafe fn moments<T>(row: &Row, load: impl Fn(usize) -> T, cols: usize) -> Value<(T, T)>
where
    T: IeeeFloat
        + PartialEq
        + MemoryValue
        + ShuffleValue
        + FusedMulAdd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    f64: CastImpl<T>,
{
    let mut state = row.fold(
        Value::splat(()),
        (T::ZERO, T::ZERO, T::ZERO),
        #[inline(always)]
        |state, col, _| {
            let count = ((col / DEFAULT_LANES + 1) as f64).conv::<T>();
            update(state, load(col), count)
        },
    );
    let mut distance = DEFAULT_LANES as u32 / 2;
    while distance != 0 {
        state = state.zip(
            shuffle(state, distance, false),
            #[inline(always)]
            |a, b| combine(a, b),
        );
        distance /= 2;
    }
    // Rounded Welford merges are not exactly commutative; every lane uses the leader.
    shuffle(state, 0, true).map(
        #[inline(always)]
        |(mean, m2, _)| (mean, m2 / (cols as f64).conv::<T>()),
    )
}
