#[path = "support/cache.rs"]
mod cache;
#[path = "support/flash.rs"]
mod fixture;
use clumsy_compute::{
    BF16,
    TypedKernel,
    memory::Global,
};
use clumsy_kernels_nn::flash::*;

struct Cpu;
impl fixture::Launch for Cpu {
    unsafe fn submit<A>(&mut self, entry: TypedKernel<A>, packet: A) {
        entry.admission().unwrap()(&packet).unwrap();
        unsafe {
            entry.dispatch(packet);
        }
    }
}
impl cache::Runner for Cpu {
    fn batch(&mut self, words: &mut [u32], f: impl FnOnce(&mut Self, *mut u32)) {
        f(self, words.as_mut_ptr());
    }
}

#[test]
fn cache_entries() {
    cache::cases(&mut Cpu, true);
}

#[test]
fn shared_forward_backward() {
    fixture::cases(true, |case, data, work| {
        // SAFETY: disjoint fixture allocations remain live for synchronous dispatch.
        unsafe {
            case.run(&mut Cpu, data.as_mut_ptr(), case.meta.as_ptr(), work.as_mut_ptr());
        }
    });
}

#[test]
fn narrowed_query_split_markers_and_admission() {
    let query = [1.002f32, 2.003, f32::NAN];
    let k = [BF16::from_f32(1.); 2];
    let v = [BF16::from_f32(0.5), BF16::from_f32(1.0)];
    let tiles = [0u32, 3, 0, 0, 1, 3];
    let mut out = [99f32; 3];
    let mut lse = [99f32; 3];
    let mut partial = [99f32; 6];
    let mut split_lse = [99f32; 6];
    let mut f = Forward {
        input: Attention {
            query: Global::new(query.as_ptr()),
            key: Global::new(k.as_ptr()),
            value: Global::new(v.as_ptr()),
            tables: Global::new(core::ptr::null()),
            tiles: Global::new(tiles.as_ptr()),
            query_strides: [1; 3],
            key_strides: [1; 3],
            value_strides: [1; 3],
            tokens: 3,
            tile_count: 1,
            heads: 1,
            kv_heads: 1,
            dim: 1,
            block_size: 0,
            max_len: 3,
            scale: 1.,
            causal: 1,
            window: 0,
            masked: 0,
        },
        output: Global::new_mut(out.as_mut_ptr()),
        partial: Global::new_mut(partial.as_mut_ptr()),
        lse: Global::new_mut(split_lse.as_mut_ptr()),
        splits: 2,
        grouped: 0,
    };
    let mut c = Combine {
        partial: Global::new(partial.as_ptr()),
        lse: Global::new(split_lse.as_ptr()),
        output: f.output,
        final_lse: Global::new_mut(lse.as_mut_ptr()),
        rows: 3,
        dim: 1,
        splits: 2,
    };
    unsafe {
        f.entry().dispatch(f);
        clumsy_flash_combine_f32::TYPED.dispatch(c);
    }
    assert_eq!(
        split_lse,
        [
            f32::NEG_INFINITY,
            2.,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY
        ]
    );
    assert_eq!(lse, [f32::INFINITY, 2., f32::INFINITY]);
    assert_eq!(&out[..2], &[0., 0.5]);
    assert!(out[2].is_nan());
    f.splits = 1;
    out.fill(99.);
    lse.fill(99.);
    f.lse = Global::new_mut(lse.as_mut_ptr());
    f.output = Global::new_mut(out.as_mut_ptr());
    unsafe {
        f.entry().dispatch(f);
    }
    assert_eq!(lse, [f32::INFINITY, 2., f32::INFINITY]);
    assert_eq!(&out[..2], &[0., 0.5]);
    assert!(out[2].is_nan());
    f.input.max_len = 16384;
    assert!(f.suggested_splits(76) > 1);
    for dim in [0, 513] {
        f.input.dim = dim;
        assert!(f.entry().admission().unwrap()(&f).is_err());
    }
    let admit = clumsy_flash_combine_f32::TYPED.admission().unwrap();
    for splits in [0, 1, 129] {
        c.splits = splits;
        assert!(admit(&c).is_err());
    }
    c.splits = 128;
    c.rows = u64::MAX;
    assert!(admit(&c).is_err());
}

#[test]
fn basis_merge_skips_query_rounding() {
    let partial = [1., 1.0078125];
    // Adding ln(2) to this common LSE rounds back to the original F32.
    let lse = [16_777_216.; 2];
    let mut value = [0f32];
    let mut c = Combine {
        partial: Global::new(partial.as_ptr()),
        lse: Global::new(lse.as_ptr()),
        output: Global::new_mut(value.as_mut_ptr()),
        final_lse: Global::new_mut(core::ptr::null_mut()),
        rows: 1,
        dim: 1,
        splits: 2,
    };
    // Equal masses put the F32 result halfway between adjacent BF16 values.
    unsafe {
        clumsy_flash_combine_basis::TYPED.dispatch(c);
    }
    assert_eq!(value, [1. + 1. / 256.]);
    c.output = Global::new_mut(value.as_mut_ptr());
    unsafe {
        clumsy_flash_combine_f32::TYPED.dispatch(c);
    }
    assert_eq!(value, [1.]);
}
