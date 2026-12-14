//! Encoded staging must preserve codec rounding and the exact sixteen-byte
//! destination, including partial segments and minimally aligned source blocks.
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_nn::paged::{
    flash::Source as _,
    turboquant,
};

#[repr(C, align(16))]
struct Segment([u32; 12]);

const CANARY: u32 = 0x5a37_c91d;
const DIMS: [usize; 24] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
];

fn check_segment(segment: &Segment, expected: [BF16; 8]) {
    assert_eq!(segment.0[..4], [CANARY; 4]);
    assert_eq!(segment.0[8..], [CANARY; 4]);
    for (i, value) in expected.into_iter().enumerate() {
        assert_eq!((segment.0[4 + i / 2] >> (16 * (i % 2))) as u16, value.to_bits());
    }
}

#[test]
fn turboquant_segments_match_independent_bit_decode() {
    const HEADS: usize = 3;
    let norms = [0., -0., 0.5, 1.003_906_3, 17.25, 2.];
    for dim in DIMS {
        for bits in 1..=8usize {
            let bytes = (dim * bits).div_ceil(8);
            let mut codes = vec![0u8; norms.len() * bytes].into_boxed_slice();
            for (vector, packed) in codes.chunks_exact_mut(bytes).enumerate() {
                for coordinate in 0..dim {
                    let index = (coordinate * 17 + vector * 37) & ((1 << bits) - 1);
                    // Independent bit-at-a-time construction also leaves tail bits zero.
                    for bit in 0..bits {
                        let target = coordinate * bits + bit;
                        packed[target / 8] |= (((index >> bit) & 1) as u8) << (target % 8);
                    }
                }
            }
            let centroids = (0..1usize << bits)
                .map(|i| (i as f32 + 0.5) / (1usize << bits) as f32 - 0.5)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let source = turboquant::Source {
                codes: Global::from(codes.as_ref()),
                norms: Global::from(norms.as_slice()),
                centroids: Global::from(centroids.as_ref()),
                bits: bits as u32,
            };
            for (vector, &norm) in norms.iter().enumerate() {
                for col in (0..dim).step_by(8) {
                    let mut segment = Segment([CANARY; 12]);
                    unsafe {
                        source.stage(
                            [0; 3],
                            vector / HEADS,
                            (vector % HEADS) as u32,
                            HEADS as u32,
                            col as u32,
                            dim as u32,
                            segment.0.as_mut_ptr().add(4).cast(),
                        );
                    }
                    let expected = core::array::from_fn(|i| {
                        if col + i >= dim || norm == 0. {
                            return BF16::from_bits(0);
                        }
                        let mut index = 0usize;
                        for bit in 0..bits {
                            let position = (col + i) * bits + bit;
                            index |= (((codes[vector * bytes + position / 8] >> (position % 8)) & 1) as usize) << bit;
                        }
                        BF16::from_f32(centroids[index] * norm)
                    });
                    check_segment(&segment, expected);
                }
            }
        }
    }
}

#[test]
#[cfg(feature = "ggml")]
fn q8_segments_preserve_scale_rounding_and_block_alignment() {
    use clumsy_compute::{
        F16,
        encoding::{
            Decoded,
            Q8_0,
            empty,
        },
        memory::Memory,
    };
    use clumsy_kernels_nn::paged::q8;
    const HEADS: usize = 3;
    for dim in DIMS {
        let groups = dim.div_ceil(32);
        let blocks = (0..6 * groups)
            .map(|block| Q8_0 {
                // Include signed zero and scales that would change if rounded to BF16.
                scale: F16::from_bits([0, 0x8000, 0x3c03, 0x3555, 1, 0x4401][block % 6]),
                codes: core::array::from_fn(|i| (i as i8).wrapping_mul(17).wrapping_add(block as i8)),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let global = Global::from(blocks.as_ref());
        let source = q8::Source { blocks: global.cast() };
        let decoded = Decoded::<Q8_0, BF16, _, _>::new(global, empty());
        for vector in 0..6 {
            for col in (0..dim).step_by(8) {
                let mut segment = Segment([CANARY; 12]);
                unsafe {
                    source.stage(
                        [0; 3],
                        vector / HEADS,
                        (vector % HEADS) as u32,
                        HEADS as u32,
                        col as u32,
                        dim as u32,
                        segment.0.as_mut_ptr().add(4).cast(),
                    );
                }
                let expected = core::array::from_fn(|i| {
                    if col + i < dim {
                        unsafe { decoded.read(vector * groups * 32 + col + i) }
                    } else {
                        BF16::from_bits(0)
                    }
                });
                check_segment(&segment, expected);
            }
        }
    }
}
