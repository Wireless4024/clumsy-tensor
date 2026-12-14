//! Independent copy/phase checks adapted from support tests/cta.rs and stages.rs.
#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
#[cfg(feature = "alloc")]
use clumsy_compute::{
    layout::XorSwizzle,
    memory::Memory,
    subgroup::SubgroupValue,
    workgroup::WorkgroupValue,
};
use clumsy_compute::{
    layout::{
        Layout,
        Mapping,
    },
    memory::{
        CpAsync,
        Global,
        TiledCopy,
    },
    subgroup::{
        SubgroupWidth,
        Width,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
#[cfg(feature = "alloc")]
#[repr(C, align(64))]
struct Aligned<T>(T);
fn fails(f: impl FnOnce()) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
}

fn partition<const W: usize, const B: usize, const LANES: usize>()
where
    Width<LANES>: SubgroupWidth,
{
    for rows in [0, 1, 3, 7, 33] {
        for vectors in [0, 1, 2, 7, 33] {
            let copy = TiledCopy::<u16, W, B, LANES>::new([rows, vectors * (B / 2)]);
            let mut visits = vec![0u32; rows * vectors];
            copy.for_each(|[r, c]| {
                assert_eq!(c % (B / 2), 0);
                visits[r * vectors + c / (B / 2)] += 1;
            });
            assert!(visits.iter().all(|n| *n == 1));
            assert_eq!(copy.transactions(), rows * vectors);
            for i in 0..rows * vectors {
                assert_eq!(
                    copy.map([i % (W * LANES), i / (W * LANES)]),
                    [i / vectors, i % vectors * (B / 2)]
                );
            }
        }
    }
    let workgroup_size = W * LANES;
    for count in [
        0,
        1,
        workgroup_size - 1,
        workgroup_size,
        workgroup_size + 1,
        2 * workgroup_size - 1,
        2 * workgroup_size,
        2 * workgroup_size + 1,
    ] {
        let copy = TiledCopy::<u16, W, B, LANES>::new([1, count * (B / 2)]);
        let mut actual = Vec::new();
        copy.for_each(|c| actual.push(c));
        let mut expected = Vec::new();
        for local_id in 0..workgroup_size {
            let mut i = local_id;
            while i < count {
                expected.push([0, i * (B / 2)]);
                i += workgroup_size;
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(copy.rounds(), count.div_ceil(workgroup_size));
    }
}
#[test]
fn exact_coverage_and_oracle_work_item_order() {
    macro_rules! go {
        ($w:literal,$l:literal) => {
            partition::<$w, 4, $l>();
            partition::<$w, 8, $l>();
            partition::<$w, 16, $l>();
        };
    }
    go!(1, 32);
    go!(2, 32);
    go!(3, 32);
    go!(4, 32);
    go!(8, 32);
    go!(32, 32);
    go!(1, 64);
    go!(3, 64);
    go!(16, 64);
}
#[test]
fn empty_and_invalid_metadata_do_not_access_memory() {
    fails(|| {
        let _ = TiledCopy::<u16, 4, 16>::new([1, 7]);
    });
    fails(|| {
        let _ = TiledCopy::<u32, 4, 16>::new([usize::MAX, 4]);
    });
    fails(|| {
        let _ = TiledCopy::<u8, 33, 16>::new([1, 16]);
    });
    fails(|| {
        let _ = TiledCopy::<u8, 17, 16, 64>::new([1, 16]);
    });
    fails(|| {
        let _ = TiledCopy::<[u8; 0], 4, 16>::new([1, 16]);
    });
    let empty = TiledCopy::<u8, 4, 16>::new([0, usize::MAX]);
    let bad = Layout::strided_bytes([0, 0], [usize::MAX; 2]);
    unsafe {
        empty.copy(
            &Global::from(core::ptr::null::<u8>()),
            bad,
            &Global::from(core::ptr::null_mut::<u8>()),
            bad,
        );
    }
    fails(|| {
        empty.map([0, 0]);
    });
    let copy = TiledCopy::<u8, 4, 16>::new([1, 16]);
    fails(|| {
        copy.map([128, 0]);
    });
    fails(|| {
        copy.map([0, usize::MAX]);
    });
    unsafe {
        CpAsync::staged::<3>(0, |_, _| panic!("empty producer"), |_, _| panic!("empty consumer"));
    }
}

cfg_if::cfg_if! {
 if #[cfg(feature="alloc")] {
    fn phases<const W:usize,const LANES:usize>() where Width<LANES>:SubgroupWidth {
        assert!(W*LANES<=1024);
        let mut storage=Buffer::<u32,1024>::new();let scratch=storage.memory();
        let mut values=WorkgroupValue::<_,W,LANES>::from_fn(|w|SubgroupValue::<_,LANES>::from_fn(|l|100 * w + l));
        for round in 0..3 {
            values.for_each(|w,v|v.for_each(|l,x|unsafe{scratch.set((w*LANES as u32+l) as usize, x)}));
            unsafe {clumsy_compute::workgroup::barrier();}
            values.for_each_mut(|w,v|*v=SubgroupValue::<_,LANES>::from_fn(|l|unsafe{scratch.get((((w+1)%W as u32)*LANES as u32+l) as usize)+1}));
            unsafe {clumsy_compute::workgroup::barrier();}
            values.for_each(|w,v|v.for_each(|l,x|assert_eq!(x,100*((w+round+1)%W as u32)+l+round+1)));
        }
    }
    #[test]
    fn persistent_cross_subgroup_phases_use_one_scratchpad() {phases::<1,32>();phases::<2,32>();phases::<3,32>();phases::<4,32>();phases::<8,32>();phases::<32,32>();phases::<1,64>();phases::<3,64>();phases::<16,64>();}
    #[cfg(debug_assertions)]
    #[test]
    fn diagnostics_preserve_mapping_shape_and_contiguity() {
        let copy=TiledCopy::<u8,4,16>::new([1,16]);
        let mut src_storage=Buffer::<u8,128>::new();let src=src_storage.memory();
        let mut dst_storage=Buffer::<u8,128>::new();let dst=dst_storage.memory();
        let good=Layout::row_major::<u8>([1,16]);
        for i in 0..128 {unsafe{src.set(i, i as u8);}}
        #[cfg(debug_assertions)] {
            fails(||unsafe{copy.copy(&src,Layout::strided_bytes([1,16],[64,2]),&dst,good);});
            fails(||unsafe{copy.copy(&src,good,&dst,good.then(XorSwizzle::<1,0,2>));});
            fails(||unsafe{copy.copy(&src,Layout::row_major::<u8>([1,8]),&dst,good);});
        }
    }
    #[test]
    fn prefetch_preserves_transaction_extent() {
        use clumsy_compute::memory::L2Prefetch::*;
        let input = Aligned([11u32, 13, 17, 19]);
        let layout = Layout::row_major::<u32>([1, 4]);
        for hint in [None, B64, B128, B256] {
            let mut result = Aligned([0u32; 8]);
            unsafe {
                TiledCopy::<u32, 1, 16>::new([1, 4]).copy_async_with_hint(
                    hint, &Global::from(&input.0), layout, &Global::from(&mut result.0), layout);
                CpAsync::commit_group().wait();
            }
            assert_eq!(result.0, [11, 13, 17, 19, 0, 0, 0, 0]);
        }
    }
    #[test]
    fn synchronous_and_async_copies_share_mapping_policy() {
        use core::cell::Cell;
        struct Traced {layout:Layout<2>,checked:Cell<usize>,unchecked:Cell<usize>}
        impl Mapping for Traced {
            type Input=[usize;2];type Output=usize;
            fn map(&self,c:Self::Input)->usize {self.checked.set(self.checked.get()+1);self.layout.map(c)}
            unsafe fn map_unchecked(&self,c:Self::Input)->usize {
                self.unchecked.set(self.unchecked.get()+1);unsafe {self.layout.map_unchecked(c)}
            }
        }
        let input=Aligned(core::array::from_fn::<_,32,_>(|i|i as u32*7));
        let mut output=Aligned([0xa5a5a5a5u32;32]);
        let mut storage=Buffer::<u32,32>::new();let scratch=storage.memory();
        let copy=TiledCopy::<u32,1,16>::new([2,4]);
        let traced=Traced {layout:Layout::strided_bytes([2,4],[32,4]),checked:Cell::new(0),unchecked:Cell::new(0)};
        let layout=(&traced).then(clumsy_compute::layout::ByteOffset(16));
        unsafe {
            copy.copy_async(&Global::from(&input.0),&layout,&scratch,&layout);
            CpAsync::commit_group().wait();
            copy.copy(&scratch,&layout,&Global::from(&mut output.0),&layout);
        }
        for i in 0..32 {assert_eq!(output.0[i],if (4..8).contains(&i)||(12..16).contains(&i) {input.0[i]}else{0xa5a5a5a5});}
        if cfg!(debug_assertions) {
            assert!(traced.checked.get()>0);assert_eq!(traced.unchecked.get(),0);
        } else {
            assert_eq!(traced.checked.get(),0);assert_eq!(traced.unchecked.get(),8);
        }
    }
    fn staged<const W:usize,const B:usize,const S:usize>(steps:usize,transactions:usize,swizzle:bool) {
        // 64-byte physical row pitches make the vector-preserving XOR map valid.
        let cols=64/B;let rows=transactions.div_ceil(cols);
        // Use whole rows here; one-row shapes also test partially occupied workgroups.
        let shape=[rows,64];let input_pitch=80;let scratch_pitch=96;let output_pitch=112;
        let stage_bytes=rows*scratch_pitch;
        let input=Aligned(core::array::from_fn::<_,65536,_>(|i|(i*37+11)as u8));
        let mut output=Aligned([0xa5u8;65536]);
        assert!(S*stage_bytes<=1152);
        let mut storage=Buffer::<u8,1152>::new();let scratch=storage.memory();
        let copy=TiledCopy::<u8,W,B>::new(shape);
        let source=Global::from(&input.0);let destination=Global::from(&mut output.0);
        let global=Layout::strided_bytes(shape,[input_pitch,1]);
        let local=Layout::strided_bytes(shape,[scratch_pitch,1]);
        let out=Layout::strided_bytes(shape,[output_pitch,1]);
        // Runtime selection keeps one mapping type; the independent expected
        // values below use row/column addressing, not the same mapping routines.
        struct Swizzle(bool);
        impl Mapping for Swizzle {type Input=usize;type Output=usize;fn map(&self,x:usize)->usize {if self.0 {XorSwizzle::<1,4,2>.map(x)}else{x}}}
        unsafe {CpAsync::staged::<S>(steps,
            |step,slot|copy.copy_async(&source,global.then(clumsy_compute::layout::ByteOffset(step*rows*input_pitch)),
                &scratch,local.then(Swizzle(swizzle)).then(clumsy_compute::layout::ByteOffset(slot*stage_bytes))),
            |step,slot|copy.copy(&scratch,local.then(Swizzle(swizzle)).then(clumsy_compute::layout::ByteOffset(slot*stage_bytes)),
                &destination,out.then(clumsy_compute::layout::ByteOffset(step*rows*output_pitch))));}
        for (i,&value) in output.0.iter().enumerate() {
            let r=i/output_pitch;let c=i%output_pitch;
            let expected=if r<steps*rows && c<64 {input.0[r*input_pitch+c]}else{0xa5};
            assert_eq!(value,expected,"S={S} W={W} B={B} steps={steps} swizzle={swizzle} byte={i}");
        }
    }
    #[test]
    fn staged_tiled_copies_preserve_pitches_swizzles_prefill_and_drain() {
        for steps in [0,1,2,3,4,5,8,17] {for sw in [false,true] {
            staged::<1,4,1>(steps,16,sw);staged::<3,8,2>(steps,16,sw);staged::<4,16,3>(steps,16,sw);
        }}
        let input=Aligned(core::array::from_fn::<_,76,_>(|i|i as u32*7));let mut output=Aligned([0u32;76]);
        let mut storage=Buffer::<u32,12>::new();let scratch=storage.memory();let copy=TiledCopy::<u32,4,16>::new([1,4]);
        let layout=Layout::row_major::<u32>([1,4]);
        unsafe {CpAsync::staged::<3>(19,
            |s,t|copy.copy_async(&Global::from(&input.0),layout.then(clumsy_compute::layout::ByteOffset(s*16)),&scratch,layout.then(clumsy_compute::layout::ByteOffset(t*16))),
            |s,t|copy.copy(&scratch,layout.then(clumsy_compute::layout::ByteOffset(t*16)),&Global::from(&mut output.0),layout.then(clumsy_compute::layout::ByteOffset(s*16))));}
        assert_eq!(input.0,output.0);
    }
 }
}
