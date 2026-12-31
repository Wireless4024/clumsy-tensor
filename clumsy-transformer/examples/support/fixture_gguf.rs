//! Minimal deterministic fixture writer; tensor shapes use the logical order.
fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}

/// GGUF weight names require an architecture binding; model-order keys do not.
pub fn gguf(architecture: Option<&str>, entries: &[(String, Vec<usize>, u32, Vec<u8>)]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    bytes.extend(u64::from(architecture.is_some()).to_le_bytes());
    if let Some(architecture) = architecture {
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes()); // GGUF_TYPE_STRING
        string(&mut bytes, architecture);
    }
    let mut offset = 0usize;
    for (name, shape, kind, payload) in entries {
        string(&mut bytes, name);
        bytes.extend((shape.len() as u32).to_le_bytes());
        for &dimension in shape.iter().rev() {
            bytes.extend((dimension as u64).to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend((offset as u64).to_le_bytes());
        offset = (offset + payload.len()).next_multiple_of(32);
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    for (_, _, _, payload) in entries {
        bytes.extend(payload);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
    }
    bytes
}
