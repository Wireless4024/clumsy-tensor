use clumsy_compute::{
    DType,
    nn::{
        Gemm,
        GemmMode,
    },
};

#[test]
fn gemm_flags_resolve_only_for_their_working_precision() {
    for reduced_precision in [false, true] {
        for reduced_accumulator_precision in [false, true] {
            let op = Gemm {
                reduced_precision,
                reduced_accumulator_precision,
            };
            assert_eq!(
                op.mode(DType::F32),
                Some(if reduced_precision {
                    GemmMode::Tf32
                } else {
                    GemmMode::F32
                })
            );
            assert_eq!(op.mode(DType::F64), Some(GemmMode::F64));
            assert_eq!(
                op.mode(DType::F16),
                Some(if reduced_accumulator_precision {
                    GemmMode::F16F16
                } else {
                    GemmMode::F16F32
                })
            );
            assert_eq!(op.mode(DType::BF16), Some(GemmMode::BF16F32));
            for dtype in [DType::F8E4M3FN, DType::F8E5M2] {
                assert_eq!(
                    op.mode(dtype),
                    Some(if reduced_accumulator_precision {
                        GemmMode::FP8F16
                    } else {
                        GemmMode::FP8F32
                    })
                );
            }
            for dtype in [DType::U8, DType::I32, DType::F4E2M1FN] {
                assert_eq!(op.mode(dtype), None);
            }
        }
    }
    assert_eq!(Gemm::default().mode(DType::F32), Some(GemmMode::F32));
}
