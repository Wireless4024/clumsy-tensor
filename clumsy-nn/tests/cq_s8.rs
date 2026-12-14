#[test]
fn export_never_selects_a_cq_encoder() {
    assert!(clumsy_nn::Direct::from_name("q8s8g16").is_err());
    assert_eq!(clumsy_nn::Direct::from_name("q8_0").is_ok(), cfg!(feature = "ggml"));
}
