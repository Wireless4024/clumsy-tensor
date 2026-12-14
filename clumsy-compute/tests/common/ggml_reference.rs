use clumsy_compute::encoding::QuantizedFormat;
pub struct Case<'a> {
    pub format: QuantizedFormat,
    pub bytes: &'a [u8],
    pub values: Vec<f32>,
}
pub fn cases(mut bytes: &[u8]) -> Vec<Case<'_>> {
    assert_eq!(&bytes[..8], b"GGMLREF1");
    bytes = &bytes[8..];
    fn word(bytes: &mut &[u8]) -> usize {
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        *bytes = &bytes[4..];
        n as usize
    }
    let count = word(&mut bytes);
    let mut cases = Vec::new();
    for _ in 0..count {
        let kind = word(&mut bytes);
        let count = word(&mut bytes);
        let length = word(&mut bytes);
        use QuantizedFormat as Q;
        let format = match kind {
            8 => Q::Q8_0,
            10 => Q::Q2_K,
            12 => Q::Q4_K,
            13 => Q::Q5_K,
            14 => Q::Q6_K,
            16 => Q::IQ2_XXS,
            17 => Q::IQ2_XS,
            18 => Q::IQ3_XXS,
            19 => Q::IQ1_S,
            21 => Q::IQ3_S,
            22 => Q::IQ2_S,
            23 => Q::IQ4_XS,
            29 => Q::IQ1_M,
            _ => panic!("unknown oracle kind {kind}"),
        };
        assert_eq!(count, format.block_values());
        assert_eq!(length, format.block_bytes());
        let block = &bytes[..length];
        bytes = &bytes[length..];
        let values = bytes[..count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        bytes = &bytes[count * 4..];
        cases.push(Case {
            format,
            bytes: block,
            values,
        });
    }
    assert!(bytes.is_empty());
    cases
}
