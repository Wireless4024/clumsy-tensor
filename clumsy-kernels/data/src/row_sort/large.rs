//! Parallel stable row sorting: bounded radix runs followed by merge dispatches.
//! Each pair of runs is merged by stable insertion ranks or output partitions.
use super::{
    SortKey,
    ordered,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    TypedKernel,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    sort::row,
};

pub const RUN_COLS: u64 = 4096;

/// Dense source and disjoint previous/output matrices. Every seed initializes
/// its full output; each merge reads the preceding dispatch's initialized data.
/// Argsort intermediates hold original columns with the ordered key in the high
/// [`row::run_key_bits`] bits. Only the final merge emits plain U32 columns.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args<T, U> {
    pub source: Global<T>,
    pub previous: Global<U>,
    pub output: Global<U, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub run_cols: u64,
    pub flags: u32,
    pub reserved: u32,
}

/// Typed seed and merge entries for one source/output representation.
#[derive(Clone, Copy)]
pub struct Entries<T, U> {
    pub runs: TypedKernel<Args<T, U>>,
    pub merge: TypedKernel<Args<T, U>>,
}

#[cfg(clumsy_host)]
fn extent<T, U>(rows: u64, cols: u64, flags: u32) -> Result<u64, LaunchError> {
    if flags & !3 != 0 || cols > u32::MAX as u64 {
        return Err(LaunchError::InvalidWork("invalid large row sort columns or flags"));
    }
    let count = rows.checked_mul(cols).ok_or(LaunchError::ArithmeticOverflow)?;
    let width = size_of::<T>().max(size_of::<U>());
    if width == 0 || count > (isize::MAX as usize / width) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(count)
}

/// Allocation-free bounded schedule using one output-sized scratch allocation.
/// The final stage always writes the result, avoiding a terminal copy.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct Plan<T, U> {
    entries: Entries<T, U>,
    rows: u64,
    cols: u64,
    flags: u32,
    merges: u32,
}
#[cfg(clumsy_host)]
impl<T: Copy, U: Copy> Plan<T, U> {
    pub fn new(entries: Entries<T, U>, rows: usize, cols: usize, sort: super::Sort) -> Result<Self, LaunchError> {
        extent::<T, U>(rows as u64, cols as u64, sort.flags())?;
        if rows == 0 || cols <= RUN_COLS as usize {
            return Err(LaunchError::InvalidWork(
                "large row sort needs nonempty rows wider than one run",
            ));
        }
        let runs = (cols as u64).div_ceil(RUN_COLS);
        let merges = u64::BITS - (runs - 1).leading_zeros();
        Ok(Self {
            entries,
            rows: rows as u64,
            cols: cols as u64,
            flags: sort.flags(),
            merges,
        })
    }
    /// Bind disjoint source, output and scratch extents. The entry safety
    /// contracts apply when the resulting sequence is dispatched in order.
    pub fn bind(self, source: *const T, output: *mut U, scratch: *mut U) -> Dispatches<T, U> {
        Dispatches {
            plan: self,
            source,
            output,
            scratch,
            stage: 0,
        }
    }
}

/// At most 21 dispatches: one seed and 20 merges for U32-sized row indices.
#[cfg(clumsy_host)]
pub struct Dispatches<T, U> {
    plan: Plan<T, U>,
    source: *const T,
    output: *mut U,
    scratch: *mut U,
    stage: u32,
}
#[cfg(clumsy_host)]
impl<T: Copy, U: Copy> Iterator for Dispatches<T, U> {
    type Item = (TypedKernel<Args<T, U>>, Args<T, U>);
    fn next(&mut self) -> Option<Self::Item> {
        if self.stage > self.plan.merges {
            return None;
        }
        let to_result = self.stage % 2 == self.plan.merges % 2;
        let args = Args {
            source: Global::new(self.source),
            previous: Global::new(if to_result { self.scratch } else { self.output }),
            output: Global::new_mut(if to_result { self.output } else { self.scratch }),
            rows: self.plan.rows,
            cols: self.plan.cols,
            run_cols: if self.stage == 0 {
                RUN_COLS
            } else {
                RUN_COLS << (self.stage - 1)
            },
            flags: self.plan.flags,
            reserved: 0,
        };
        let entry = if self.stage == 0 {
            self.plan.entries.runs
        } else {
            self.plan.entries.merge
        };
        self.stage += 1;
        Some((entry, args))
    }
}

#[clumsy_compute::kernel(plan)]
fn runs_plan<T: SortKey, U>(args: &Args<T, U>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let count = extent::<T, U>(args.rows, args.cols, args.flags)?;
    if args.run_cols != RUN_COLS {
        return Err(LaunchError::InvalidWork("invalid seed run width"));
    }
    if count == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let work = args.rows * args.cols.div_ceil(RUN_COLS);
    let config = LaunchConfig {
        workgroup_count: [work.min(u64::from(context.gpu.max_grid(0, 128))) as u32, 1, 1],
        workgroup_size: [128, 1, 1],
        // The padded exchange holds transformed words, even for byte and half
        // keys. Its minimum size (4224 U32s) also covers the 1156 counters.
        dynamic_shared_bytes: 4224 * size_of::<T::Bits>(),
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: work,
    }))
}
#[clumsy_compute::kernel(plan)]
fn merge_plan<T, U>(args: &Args<T, U>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let count = extent::<T, U>(args.rows, args.cols, args.flags)?;
    if args.run_cols < RUN_COLS || !args.run_cols.is_power_of_two() || args.run_cols >= args.cols {
        return Err(LaunchError::InvalidWork("invalid merge run width"));
    }
    LaunchPlan::linear(count, 256, 4, context)
}

#[inline(always)]
fn partition(mut low: u32, mut high: u32, before: impl Fn(u32) -> bool) -> u32 {
    while low < high {
        let mid = low + (high - low) / 2;
        if before(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

#[inline(always)]
unsafe fn merge<T: SortKey, U: MemoryValue, const INDICES: bool>(args: &impl ArgsView<T, U>) {
    let cols = args.cols();
    let count = args.rows() * cols;
    let width = args.run_cols() as u32;
    let key_bits = row::run_key_bits::<T>(cols);
    let index_mask = if args.run_cols() * 2 >= cols {
        u32::MAX >> key_bits
    } else {
        u32::MAX
    };
    let mut at = execution::global_id_x() as u64;
    let step = execution::global_size_x() as u64;
    while at < count {
        let column = (at % cols) as u32;
        let row = (at - u64::from(column)) as usize;
        // The checked power-of-two width is the bit distinguishing the two runs.
        let run = column & !(width - 1);
        let other = run ^ width;
        let left = run.min(other);
        let right = run.max(other);
        let right_len = width.min((cols as u32).saturating_sub(right));
        let key = |col: u32| {
            let pos = row + col as usize;
            if INDICES {
                let index = args.previous().cast::<u32>().get(pos);
                if key_bits != 0 {
                    (0, index)
                } else {
                    (ordered(args.source().get(row + index as usize), args.flags()), index)
                }
            } else {
                (ordered(args.previous().cast::<T>().get(pos), args.flags()), 0)
            }
        };
        // Searching a full run takes up to log2(width) + 1 comparisons. Below
        // half a run, partitioning the output prefix by its right-hand count
        // shortens that worst case even with the final selection comparison.
        let (from, to) = if right_len < width / 2 {
            let rank = column - left;
            let n = partition(rank.saturating_sub(width), rank.min(right_len), |j| {
                // j < rank and j < right_len: both candidates exist.
                key(right + j) < key(column - j - 1)
            });
            let i = column - n;
            let j = right + n;
            let from = if n == right_len || (i < right && key(i) <= key(j)) {
                i
            } else {
                j
            };
            (from, column)
        } else {
            // A left input counts strictly smaller peers; a right input also
            // counts equals. With its own run offset this is a unique stable rank.
            let value = key(column);
            let len = if run == right { width } else { right_len };
            let earlier = partition(0, len, |j| {
                let peer = key(other + j);
                peer < value || (run == right && peer == value)
            });
            (column, left + (column - run) + earlier)
        };
        let from = row + from as usize;
        let to = row + to as usize;
        if INDICES {
            args.output()
                .cast::<u32>()
                .set(to, args.previous().cast::<u32>().get(from) & index_mask);
        } else {
            args.output().set(to, args.previous().get(from));
        }
        at += step;
    }
}

macro_rules! entries {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=runs_plan)]
    /// # Safety
    /// Valid dense disjoint source/output; flags and sizes satisfy runs_plan.
    /// Native participants and shared bytes satisfy row::argsort_runs.
    /// Output uses the argsort intermediate representation in [`Args`].
    pub unsafe fn [<clumsy_argsort_runs_ $name>](args:Args<$ty,u32>) {
        row::argsort_runs(args.source,args.output,args.rows,args.cols,args.flags);
    }
    #[clumsy_compute::kernel(launch=runs_plan)]
    /// # Safety
    /// The same contract as the argsort seed, with same-dtype output storage.
    pub unsafe fn [<clumsy_sort_keys_runs_ $name>](args:Args<$ty,$ty>) {
        row::keys_runs(args.source,args.output,args.rows,args.cols,args.flags);
    }
    #[clumsy_compute::kernel(launch=merge_plan)]
    /// # Safety
    /// Source and previous cover rows*cols initialized values; previous contains
    /// in-range original columns encoded as in [`Args`]. For disjoint writes each run_cols run must be
    /// sorted by (ordered source key, original column) under the supplied flags.
    /// Output is disjoint and writable for the same count. Sizes/flags satisfy merge_plan.
    pub unsafe fn [<clumsy_argsort_merge_ $name>](args:Args<$ty,u32>) {merge::<$ty,u32,true>(&args);}
    #[clumsy_compute::kernel(launch=merge_plan)]
    /// # Safety
    /// Previous covers rows*cols initialized keys. For disjoint writes each run_cols
    /// run must be sorted under the supplied flags. Output is disjoint and writable
    /// for the same count. Sizes/flags satisfy merge_plan.
    pub unsafe fn [<clumsy_sort_keys_merge_ $name>](args:Args<$ty,$ty>) {merge::<$ty,$ty,false>(&args);}
)+}};}
entries!(u8=>u8,u16=>u16,u32=>u32,i64=>i64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,f32=>f32,f64=>f64);

#[cfg(all(test, clumsy_host))]
mod tests {
    #[test]
    fn packet_extents_and_flags_are_checked() {
        assert_eq!(super::extent::<f32, u32>(3, 4097, 3).unwrap(), 12291);
        assert!(super::extent::<f32, u32>(1, 4097, 4).is_err());
        assert!(super::extent::<f64, u32>(u64::MAX, 4097, 0).is_err());
        assert!(super::extent::<f64, f64>(1, u32::MAX as u64 + 1, 0).is_err());
    }
}
