//! The same pitched/swizzled copy schedule for native CUDA and AMD fixtures.
use clumsy_compute::{
    layout::{
        ByteOffset,
        Layout,
        Mapping,
        XorSwizzle,
    },
    memory::{
        CpAsync,
        Global,
        SharedMemory,
        TiledCopy,
    },
    subgroup::{
        SubgroupWidth,
        Width,
    },
};

#[inline(always)]
pub unsafe fn run<const S: usize, const W: usize, const B: usize, const N: usize>(
    scratch: &SharedMemory<u8>,
    input: *const u8,
    out: *mut u8,
    steps: u32,
    rows: u32,
    cols: u32,
    swizzle: u32,
) where
    Width<N>: SubgroupWidth,
{
    let shape = [rows as usize, cols as usize];
    let copy = TiledCopy::<u8, W, B, N>::new(shape);
    let source = Global::from(input);
    let target = Global::from(out);
    let src = Layout::strided_bytes(shape, [80, 1]);
    let dst = Layout::strided_bytes(shape, [112, 1]);
    let local = Layout::strided_bytes(shape, [96, 1]);
    struct Swizzle(bool);
    impl Mapping for Swizzle {
        type Input = usize;
        type Output = usize;
        fn map(&self, x: usize) -> usize {
            if self.0 { XorSwizzle::<1, 4, 2>.map(x) } else { x }
        }
        unsafe fn map_unchecked(&self, x: usize) -> usize {
            self.map(x)
        }
    }
    CpAsync::staged::<S>(
        steps as usize,
        |step, slot| {
            copy.copy_async(
                &source,
                src.then(ByteOffset(step * shape[0] * 80)),
                scratch,
                local.then(Swizzle(swizzle != 0)).then(ByteOffset(slot * 4096)),
            )
        },
        |step, slot| {
            copy.copy(
                scratch,
                local.then(Swizzle(swizzle != 0)).then(ByteOffset(slot * 4096)),
                &target,
                dst.then(ByteOffset(step * shape[0] * 112)),
            )
        },
    );
}
