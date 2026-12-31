//! A record names a member of a typed menu. Never look up a symbol supplied
//! by the cache or use cached integers to construct kernel arguments.
use super::*;
use crate::autotune::{
    AutotunableImpl,
    NoApplicableCandidate,
};
use clumsy_compute::{
    DType,
    Scalar,
    memory::Memory,
    ops::{
        NumericalPolicy,
        Policy,
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    marker::PhantomData,
};

// Dimensions and two batch strides, inline through two batch axes.
type Axes = SmallVec<[u64; 6]>;

#[derive(Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub(super) struct Key {
    input: DType,
    output: DType,
    half_sums: bool,
    numerical: u8,
    math: u8,
    mnk: [u32; 3],
    len: u64,
    strides: [[u32; 2]; 2],
    axes: Axes,
    alignment: [u8; 3],
    bias: Option<(u64, u8)>,
}

// Include sector crossings as well as the narrower packet alignments.
fn alignment(address: usize) -> u8 {
    (address & 31) as u8
}

impl Key {
    fn new<T: Scalar, D: Scalar>(a: &GemmArgs<T, T, D>, axes: &[u64], half_sums: bool) -> Self {
        Self {
            input: T::DTYPE,
            output: D::DTYPE,
            half_sums,
            numerical: NumericalPolicy::default() as u8,
            math: Policy::default() as u8,
            mnk: [a.m, a.n, a.k],
            len: a.len,
            strides: [a.lhs_strides, a.rhs_strides],
            axes: axes.into(),
            alignment: [
                alignment(a.lhs.as_ptr().addr()),
                alignment(a.rhs.as_ptr().addr()),
                alignment(a.output.as_ptr().addr()),
            ],
            bias: None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(super) struct Recipe {
    entry: Cow<'static, str>,
    // The paired and square workers share one symbol. Direct entries have
    // fixed geometry, so they need neither a width nor a plane count.
    split: Option<(u32, u32)>,
}

impl Recipe {
    pub(super) fn direct<A>(kernel: TypedKernel<A>) -> Self {
        Self {
            entry: Cow::Borrowed(kernel.name()),
            split: None,
        }
    }

    fn split<O>(s: &SplitK<O>) -> Self {
        Self {
            entry: Cow::Borrowed(s.partial.name()),
            split: Some(s.geometry()),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Choice<B>(Recipe, PhantomData<B>);
impl<B> Clone for Choice<B> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}
impl<B> PartialEq for Choice<B> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<B> Eq for Choice<B> {}

pub(super) struct Invocation {
    pub product: Bound,
    pub axes: Axes,
}

impl Bound {
    fn key(&self, axes: &[u64]) -> Key {
        match self {
            Self::Bf16(a, _) => {
                let mut key = Key::new(&a.gemm, axes, false);
                let bias = a.bias.as_ptr();
                key.bias = (!bias.is_null()).then(|| (a.bias_stride, alignment(bias.addr())));
                key
            }
            Self::Bf16F32(a, _) => Key::new(a, axes, false),
            Self::F16F32(a, _) => Key::new(a, axes, false),
            Self::Tf32(a, _) => Key::new(a, axes, false),
            Self::F16(a, _, op) => Key::new(a, axes, op.reduced_accumulator_precision),
            Self::E4M3(a, _, op) => Key::new(a, axes, op.reduced_accumulator_precision),
            Self::E5M2(a, _, op) => Key::new(a, axes, op.reduced_accumulator_precision),
        }
    }

    // The ordinary selector ranks, but does not authorize, a launch. Keep
    // its direct alternative immediately after a preferred split.
    fn preferred(&self) -> [Option<Recipe>; 2] {
        fn bf<A, O>(plan: gemm::Bf16Plan<A, O>) -> [Option<Recipe>; 2] {
            [
                plan.split.as_ref().map(Recipe::split),
                Some(Recipe::direct(plan.direct)),
            ]
        }
        let direct = match self {
            Self::Bf16(a, i) => return bf(gemm::select_bf16(a, Some(i))),
            Self::Bf16F32(a, i) => return bf(gemm::select_bf16_f32(a, Some(i))),
            Self::F16F32(a, i) => Some(Recipe::direct(gemm::select_f16_f32(a, Some(i)))),
            Self::Tf32(a, i) => Some(Recipe::direct(gemm::select_f32(
                a,
                Gemm {
                    reduced_precision: true,
                    ..Gemm::default()
                },
                Some(i),
            ))),
            Self::F16(a, i, op) => Some(Recipe::direct(gemm::select_f16(a, *op, Some(i)))),
            Self::E4M3(a, i, op) => gemm::select_f8e4m3fn(a, *op, Some(i)).map(Recipe::direct),
            Self::E5M2(a, i, op) => gemm::select_f8e5m2(a, *op, Some(i)).map(Recipe::direct),
        };
        [None, direct]
    }

    fn choices<B>(&self, level: TuningLevel) -> Vec<Choice<B>> {
        let mut list = Vec::new();
        let mut offer = |recipe| {
            let choice = Choice(recipe, PhantomData);
            if !list.contains(&choice) {
                list.push(choice);
            }
        };
        let [split, direct] = self.preferred();
        let try_split = level == TuningLevel::Plans && split.is_none();
        [split, direct].into_iter().flatten().for_each(&mut offer);
        // A shortlist compares the ordinary plan with a direct alternative
        // and a partitioned one where available, not just three plane counts.
        if try_split {
            self.splits(2, &mut offer, 1);
        }
        self.direct(&mut offer);
        if level >= TuningLevel::Parameters {
            for parts in [2, 4, 8] {
                self.splits(parts, &mut offer, usize::MAX);
            }
        }
        if level == TuningLevel::Plans {
            list.truncate(3);
        }
        list
    }

    fn splits(&self, parts: u32, mut offer: impl FnMut(Recipe), count: usize) {
        match self {
            Self::Bf16(a, i) => split::splits_bf16(a, i, parts)
                .take(count)
                .for_each(|s| offer(Recipe::split(&s))),
            Self::Bf16F32(a, i) => split::splits_bf16_f32(a, i, parts)
                .take(count)
                .for_each(|s| offer(Recipe::split(&s))),
            _ => (),
        }
    }
}

impl<B: NativeLoader> AutotunableImpl for Choice<B> {
    const CACHE_FAMILY: &'static str = "dense-mma-v1";
    type Key = Key;
    type Args = Invocation;
    type Runtime<'a> = Runtime<'a, B>;
    type Prepared = Prepared<B>;

    fn key(args: &Invocation) -> Key {
        args.product.key(&args.axes)
    }

    fn key_heap_bytes(key: &Key) -> usize {
        if key.axes.spilled() {
            key.axes.capacity() * size_of::<u64>()
        } else {
            0
        }
    }

    fn heap_bytes(&self) -> usize {
        match &self.0.entry {
            Cow::Borrowed(_) => 0,
            Cow::Owned(name) => name.capacity(),
        }
    }

    fn heuristic(rt: &mut Runtime<'_, B>, args: &Invocation) -> Result<(Self, Prepared<B>)> {
        for recipe in args.product.preferred().into_iter().flatten() {
            let choice = Self(recipe, PhantomData);
            if let Some(prepared) = choice.prepare(rt, args)? {
                return Ok((choice, prepared));
            }
        }
        let mut fallback = None;
        args.product.direct(|recipe| {
            if fallback.is_none() {
                let choice = Self(recipe, PhantomData);
                fallback = choice.prepare(rt, args).transpose().map(|p| p.map(|p| (choice, p)));
            }
        });
        fallback.unwrap_or_else(|| Err(NoApplicableCandidate.into()))
    }

    fn candidates(_: &Runtime<'_, B>, args: &Invocation, level: TuningLevel) -> Result<Vec<Self>> {
        Ok(args.product.choices(level))
    }

    fn prepare(&self, rt: &mut Runtime<'_, B>, args: &Invocation) -> Result<Option<Prepared<B>>> {
        let recipe = &self.0;
        if let Some((_, parts)) = recipe.split {
            macro_rules! bind {
                ($workers:expr, $sum:ident, $variant:ident) => {{
                    let Some(worker) = $workers.into_iter().find(|s| Recipe::split(s) == *recipe) else {
                        return Ok(None);
                    };
                    rt.prepare_split(worker, split::$sum::TYPED)
                        .map(|p| p.map(Prepared::$variant))
                }};
            }
            return match &args.product {
                Bound::Bf16(a, i) => bind!(split::splits_bf16(a, i, parts), clumsy_gemm_sum_bf16, SumBf16),
                Bound::Bf16F32(a, i) => bind!(split::splits_bf16_f32(a, i, parts), clumsy_gemm_sum_f32, SumF32),
                _ => Ok(None),
            };
        }
        args.product.prepare_direct(rt.modules, &recipe.entry)
    }

    unsafe fn run(&self, rt: &mut Runtime<'_, B>, prepared: &mut Prepared<B>) -> Result<()> {
        // SAFETY: each pass overwrites its whole destination; no timed call
        // consumes the result of a previous repetition.
        unsafe { prepared.run(rt) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute::launch::Backend;
    use core::ptr::{
        null,
        null_mut,
        without_provenance,
    };

    #[test]
    fn plans_keep_the_compact_fallback_and_compare_packet_tiles() {
        let image = HalfImage {
            gpu: crate::module_runtime::test_gpu(Backend::Cuda),
            wide_bf16_f32: false,
            wide_f16_f32: false,
            wide_bf16: false,
            wide_f16: false,
            packed_bf16: true,
            packed_f16: false,
            packed_bf16_f32: false,
            packed_acc16: false,
            split_bf16: false,
            split_bf16_f32: false,
            split_packed_bf16_f32: false,
            split_bt_words: false,
            split_edges: false,
            split_wave: false,
        };
        let plans = |m, n, k| {
            let a = Bf16Args {
                gemm: GemmArgs {
                    lhs: Global::new(null()),
                    rhs: Global::new(null()),
                    output: Global::new_mut(null_mut()),
                    axes: Global::new(null()),
                    len: u64::from(m) * u64::from(n),
                    m,
                    n,
                    k,
                    batch_rank: 0,
                    lhs_strides: [k, 1],
                    rhs_strides: [n, 1],
                },
                bias: Global::new(null()),
                bias_stride: 0,
            };
            Bound::Bf16(a, image)
                .choices::<()>(TuningLevel::Plans)
                .into_iter()
                .map(|choice| choice.0.entry)
                .collect::<Vec<_>>()
        };
        let compact = "clumsy_gemm_bf16_32x32";
        let large = "clumsy_gemm_bf16_packed_64x64";
        assert_eq!(plans(96, 256, 320), ["clumsy_gemm_bf16_packed_32x32", compact, large]);
        // Only the preferred packet depth fits. Compare with the unmasked
        // tile instead of timing the same packet twice or another masked tile.
        assert_eq!(plans(256, 1920, 288), [large, compact, "clumsy_gemm_bf16_128x64"]);
    }

    #[test]
    fn cache_matches_layout_not_addresses_and_rechecks_image_and_alignment() {
        let image = F32Image {
            gpu: crate::module_runtime::test_gpu(Backend::Cuda),
            tf32: true,
            packed_tf32: true,
        };
        let mut a = GemmArgs {
            lhs: Global::new(without_provenance(32)),
            rhs: Global::new(null()),
            output: Global::new_mut(null_mut()),
            axes: Global::new(null()),
            len: 64 * 64,
            m: 64,
            n: 64,
            k: 128,
            batch_rank: 0,
            lhs_strides: [128, 1],
            rhs_strides: [1, 128],
        };
        let product = Bound::Tf32(a, image);
        let key = product.key(&[]);
        let packed = product
            .choices::<()>(TuningLevel::Parameters)
            .into_iter()
            .find(|c| c.0.entry.ends_with("packed_32x32"))
            .unwrap();
        let cached: Choice<()> = serde_json::from_slice(&serde_json::to_vec(&packed).unwrap()).unwrap();
        let eligible = |a, image| {
            Bound::Tf32(a, image)
                .choices::<()>(TuningLevel::Parameters)
                .contains(&cached)
        };
        a.lhs = Global::new(without_provenance(64));
        assert_eq!(key, Bound::Tf32(a, image).key(&[]));
        assert!(eligible(a, image));
        assert!(!eligible(
            a,
            F32Image {
                packed_tf32: false,
                ..image
            }
        ));
        a.lhs = Global::new(without_provenance(68));
        assert_ne!(key, Bound::Tf32(a, image).key(&[]));
        assert!(!eligible(a, image));
        a.batch_rank = 1;
        a.len *= 2;
        let broadcast = Bound::Tf32(a, image).key(&[2, 0, 8192]);
        assert_ne!(broadcast, Bound::Tf32(a, image).key(&[2, 8192, 0]));
        a.rhs_strides = [64, 1];
        assert_ne!(broadcast, Bound::Tf32(a, image).key(&[2, 0, 8192]));
    }
}
