//! Minimal deterministic fixture writer; tensor shapes use the logical order.
pub fn gguf(entries: &[(String, Vec<usize>, u32, Vec<u8>)]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut offset = 0usize;
    for (name, shape, kind, payload) in entries {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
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
