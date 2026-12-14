//! Shared native fixture body; scalar recurrence is an independent timing control.
use clumsy_compute::{
    big_integer::{
        UnsignedView,
        mul_word_into,
    },
    execution,
    memory::Global,
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};

#[inline(always)]
pub unsafe fn product<const LANES: usize>(a: *const u32, out: *mut u32, high: *mut u32, n: usize, stored: usize, m: u32)
where
    Width<LANES>: SubgroupWidth,
{
    mul_word_into::<LANES>(
        &UnsignedView::new(Global::from(a), stored).zero_extend(n),
        m,
        &UnsignedView::new(Global::from(out), n),
    )
    .for_each(
        #[inline(always)]
        |lane, value| high.add(lane as usize).write(value),
    );
}

// One scalar thread or one complete native group owns each integer. Two disjoint
// external buffers carry dependencies; no operand-sized local array is hidden.
#[inline(always)]
pub unsafe fn chain<const COOPERATIVE: bool, const LANES: usize>(
    a: *mut u32,
    b: *mut u32,
    high: *mut u32,
    n: usize,
    stride: usize,
    count: usize,
    steps: u32,
    m: u32,
) where
    Width<LANES>: SubgroupWidth,
{
    let index = execution::global_id_x() / if COOPERATIVE { LANES } else { 1 };
    if index >= count {
        return;
    }
    let mut src = a.add(index * stride);
    let mut dst = b.add(index * stride);
    let mut result = SubgroupValue::<u32, LANES>::splat(0);
    for step in 0..steps {
        if COOPERATIVE {
            result = mul_word_into::<LANES>(
                &UnsignedView::new(Global::from(src as *const u32), n),
                m,
                &UnsignedView::new(Global::from(dst), n),
            );
            if step + 1 < steps {
                SubgroupValue::<_, LANES>::splat(Width::<LANES>::FULL_MASK).sync();
            }
        } else {
            let mut carry = 0u64;
            for i in 0..n {
                let product = src.add(i).read() as u64 * m as u64 + carry;
                dst.add(i).write(product as u32);
                carry = product >> 32;
            }
            result = SubgroupValue::splat(carry as u32);
        }
        core::mem::swap(&mut src, &mut dst);
    }
    if COOPERATIVE {
        result.write_lane(high.add(index), 0);
    } else {
        result.for_each(
            #[inline(always)]
            |_, value| high.add(index).write(value),
        );
    }
}
