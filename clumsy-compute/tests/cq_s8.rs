//! The private scalar codecs do not define archive formats.
#![cfg(feature = "serde")]

use clumsy_compute::encoding::QuantizedFormat;

#[test]
fn retired_cq_tags_are_unknown_archive_formats() {
    for name in [
        "cq.q4s8.g16.v2",
        "cq.q4s8.g8.v2",
        "cq.q5s8.g8.v2",
        "cq.q6s8.g8.v2",
        "cq.q7s8.g8.v2",
        "cq.q8s8.g8.v2",
        "cq.q8s8.g16.v2",
        "cq.e4m3.x4.k256.s8.g32.v1",
        "cq.e4m3.x2.k32.s8.g32.v1",
        "cq.e4m3.x3.k256.s8.g32.v1",
        "cq.e4m3.x2.k64.s8.g32.v1",
        "cq.e4m3.x2.k256.s8.g32.v1",
    ] {
        assert!(
            serde_json::from_value::<QuantizedFormat>(name.into()).is_err(),
            "{name}"
        );
    }
    for format in [QuantizedFormat::Q8_0, QuantizedFormat::ScaledF8E4M3FN] {
        assert_eq!(
            serde_json::from_value::<QuantizedFormat>(format.name().into()).unwrap(),
            format
        );
    }
}
