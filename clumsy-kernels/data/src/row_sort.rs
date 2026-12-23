//! Per-row sorting. Integer keys order numerically; floating
//! keys use the bitwise total order, without float arithmetic or NaN conversion.
//! <https://doc.rust-lang.org/std/primitive.f32.html#method.total_cmp>
#[cfg(not(clumsy_spirv))]
use clumsy_compute::TypedKernel;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
};
// Tiled/radix routes require their packet-dependent launch and shared-memory
// contracts; the independent per-invocation heap route does not use them.
#[cfg(not(clumsy_spirv))]
pub mod large;
#[cfg(not(clumsy_spirv))]
mod tile;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SortOrder {
    #[default]
    Asc,
    Desc,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SortStability {
    #[default]
    Stable,
    Unstable,
}
/// Stable ascending by default. Unstable permits equal keys to change order.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sort {
    pub order: SortOrder,
    pub stability: SortStability,
}
impl Sort {
    pub const fn flags(self) -> u32 {
        matches!(self.order, SortOrder::Desc) as u32 | ((matches!(self.stability, SortStability::Stable) as u32) << 1)
    }
}

/// Dense disjoint matrices of `rows * cols` values. Output is U32 for argsort,
/// the source dtype for keys-only sorting. Flags: bit 0 descending, bit 1 stable.
/// Rows with zero columns touch no pointers. Nonempty extents fit isize; the
/// column count fits U32 so indices never collide with indexing's max sentinel.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct RowSortArgs<T, U> {
    pub source: Global<T>,
    pub output: Global<U, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub flags: u32,
    /// Initialized ABI padding; unused by the algorithm.
    pub reserved: u32,
}
impl<T, U> RowSortArgs<T, U> {
    pub fn new(source: *const T, output: *mut U, rows: usize, cols: usize, sort: Sort) -> Self {
        Self {
            source: Global::new(source),
            output: Global::new_mut(output),
            rows: rows as u64,
            cols: cols as u64,
            flags: sort.flags(),
            reserved: 0,
        }
    }
}
#[clumsy_compute::kernel(plan)]
fn admit<T, U>(args: &RowSortArgs<T, U>) -> Result<u64, LaunchError> {
    if args.flags & !3 != 0 {
        return Err(LaunchError::InvalidWork("invalid row sort flags"));
    }
    if args.cols > u32::MAX as u64 {
        return Err(LaunchError::InvalidWork("row sort columns exceed U32 indices"));
    }
    let count = args
        .rows
        .checked_mul(args.cols)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let width = size_of::<T>().max(size_of::<U>());
    if width == 0 || count > (isize::MAX as usize / width) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(if args.cols == 0 { 0 } else { args.rows })
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T, U>(args: &RowSortArgs<T, U>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit(args)?, 256, 4, context)
}

mod sealed {
    pub trait Key {}
}
/// Injective ascending key: equality means identical stored bits. Narrow floats
/// are compared in their own encodings, never rounded through an intermediate.
pub trait SortKey: MemoryValue + sealed::Key {
    fn sort_key(self) -> u64;
}
macro_rules! unsigned {($($ty:ty),+) => {$(
    impl sealed::Key for $ty {}
    impl SortKey for $ty {#[inline(always)] fn sort_key(self)->u64 {self as u64}}
)+};}
unsigned!(u8, u16, u32);
impl sealed::Key for i64 {}
impl SortKey for i64 {
    #[inline(always)]
    fn sort_key(self) -> u64 {
        (self as u64) ^ (1u64 << 63)
    }
}
macro_rules! floats {($($ty:ty => $bits:ty),+) => {$(
    impl sealed::Key for $ty {}
    impl SortKey for $ty {
        #[inline(always)] fn sort_key(self)->u64 {
            let bits=self.to_bits();let sign=(1 as $bits)<<(<$bits>::BITS-1);
            (if bits&sign!=0 {!bits} else {bits^sign}) as u64
        }
    }
)+};}
floats!(clumsy_compute::F16=>u16,clumsy_compute::BF16=>u16);
#[cfg(not(clumsy_spirv))]
macro_rules! tile_keys {($($ty:ty),+) => {$(
    impl sealed::Key for $ty {}
    impl SortKey for $ty {
        #[inline(always)] fn sort_key(self)->u64 {clumsy_compute::sort::row::Float::key(self,false) as u64}
    }
)+};}
#[cfg(not(clumsy_spirv))]
tile_keys!(f32, f64);
#[cfg(not(clumsy_spirv))]
pub trait RowSortKernel: SortKey {
    const ARGSORT: TypedKernel<RowSortArgs<Self, u32>>;
    const KEYS: TypedKernel<RowSortArgs<Self, Self>>;
    const LARGE_ARGSORT: Option<large::Entries<Self, u32>> = None;
    const LARGE_KEYS: Option<large::Entries<Self, Self>> = None;
}
#[inline(always)]
fn ordered<T: SortKey>(value: T, flags: u32) -> u64 {
    let key = value.sort_key();
    if flags & 1 != 0 { !key } else { key }
}
#[inline(always)]
fn each_row(rows: usize, mut body: impl FnMut(usize)) {
    let mut row = execution::global_id_x();
    let stride = execution::global_size_x();
    while row < rows {
        body(row);
        row += stride;
    }
}
// All elements are initialized before heap construction. The output itself is
// the workspace; iterative sifting needs neither recursion nor private arrays.
#[inline(always)]
unsafe fn sift<T: MemoryValue>(
    output: &impl Memory<T, Access: Writable>,
    mut root: usize,
    len: usize,
    after: &impl Fn(T, T) -> bool,
) {
    while root < len / 2 {
        let mut child = root * 2 + 1;
        if child + 1 < len && after(output.get(child + 1), output.get(child)) {
            child += 1;
        }
        let value = output.get(root);
        let other = output.get(child);
        if !after(other, value) {
            break;
        }
        output.set(root, other);
        output.set(child, value);
        root = child;
    }
}
#[inline(always)]
unsafe fn heap<T: MemoryValue>(output: impl Memory<T, Access: Writable>, len: usize, after: impl Fn(T, T) -> bool) {
    for root in (0..len / 2).rev() {
        sift(&output, root, len, &after);
    }
    for end in (1..len).rev() {
        let first = output.load::<T>();
        let last = output.get(end);
        output.store(last);
        output.set(end, first);
        sift(&output, 0, end, &after);
    }
}
/// # Safety
/// Source/output are disjoint initialized-readable/exclusively-writable dense
/// extents described by RowSortArgs. Flags and sizes satisfy plan's checks.
/// Each row has one owner; the CPU dispatch visits all rows in logical order.
#[inline(always)]
pub unsafe fn argsort<T: SortKey>(args: &impl RowSortArgsView<T, u32>) {
    let (rows, cols) = (args.rows() as usize, args.cols() as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    each_row(rows, |row| {
        let source = args.source().offset_elements(row * cols);
        let output = args.output().offset_elements(row * cols);
        let flags = args.flags();
        for i in 0..cols {
            output.set(i, i as u32);
        }
        heap(output, cols, |a: u32, b: u32| {
            let ka = ordered(source.get(a as usize), flags);
            let kb = ordered(source.get(b as usize), flags);
            ka > kb || (ka == kb && flags & 2 != 0 && a > b)
        });
    });
}
/// # Safety
/// Same dense/alias/launch contract as argsort. This entry writes only keys,
/// without an index allocation. Equal keys have identical bits, so stable and
/// unstable key-only results coincide even if equal items exchange positions.
#[inline(always)]
pub unsafe fn keys<T: SortKey>(args: &impl RowSortArgsView<T, T>) {
    let (rows, cols) = (args.rows() as usize, args.cols() as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    each_row(rows, |row| {
        let source = args.source().offset_elements(row * cols);
        let output = args.output().offset_elements(row * cols);
        let flags = args.flags();
        for i in 0..cols {
            output.set(i, source.get(i));
        }
        heap(output, cols, |a: T, b: T| ordered(a, flags) > ordered(b, flags));
    });
}
#[cfg(not(clumsy_spirv))]
macro_rules! large_entries {
    (heap, $symbol:ident) => {};
    (float, $symbol:ident) => {
        paste::paste! {
            const LARGE_ARGSORT:Option<large::Entries<Self,u32>>=Some(large::Entries {
                runs:large::[<clumsy_argsort_runs_ $symbol>]::TYPED,
                merge:large::[<clumsy_argsort_merge_ $symbol>]::TYPED,
            });
            const LARGE_KEYS:Option<large::Entries<Self,Self>>=Some(large::Entries {
                runs:large::[<clumsy_sort_keys_runs_ $symbol>]::TYPED,
                merge:large::[<clumsy_sort_keys_merge_ $symbol>]::TYPED,
            });
        }
    };
}
macro_rules! entries {($keys_cfg:meta,$large:ident,$argsort_plan:path,$keys_plan:path,$argsort:path,$keys:path;$($symbol:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=$argsort_plan, admit=admit)]
    /// # Safety
    /// Arguments satisfy row_sort::argsort's full extent, flags and alias contract.
    pub unsafe fn [<clumsy_argsort_last_ $symbol>](args:RowSortArgs<$ty,u32>) {$argsort(&args);}
    #[cfg($keys_cfg)]
    #[clumsy_compute::kernel(launch=$keys_plan, admit=admit)]
    /// # Safety
    /// Arguments satisfy row_sort::keys's full extent, flags and alias contract.
    pub unsafe fn [<clumsy_sort_keys_last_ $symbol>](args:RowSortArgs<$ty,$ty>) {$keys(&args);}
    #[cfg(not(clumsy_spirv))]
    impl RowSortKernel for $ty {
        const ARGSORT:TypedKernel<RowSortArgs<Self,u32>>=[<clumsy_argsort_last_ $symbol>]::TYPED;
        const KEYS:TypedKernel<RowSortArgs<Self,Self>>=[<clumsy_sort_keys_last_ $symbol>]::TYPED;
        large_entries!($large,$symbol);
    }
)+}};}
// Argsort writes only U32 indices, even when its read-only keys are narrow.
// Keys-only narrow rows can share a physical word with a different row owner.
entries!(not(clumsy_spirv),heap,plan,plan,argsort,keys;u8=>u8,u16=>u16,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16);
entries!(all(),heap,plan,plan,argsort,keys;u32=>u32,i64=>i64);
#[cfg(not(clumsy_spirv))]
entries!(all(),float,tile::argsort_plan,tile::keys_plan,tile::argsort,tile::keys;f32=>f32,f64=>f64);
