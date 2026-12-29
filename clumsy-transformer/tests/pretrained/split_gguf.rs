use super::*;
use clumsy_transformer::pretrained::GgufSplit;

pub(super) const FIRST: &str = "tiny-Q8_0-00001-of-00002.gguf";
pub(super) const SECOND: &str = "tiny-Q8_0-00002-of-00002.gguf";

// Two independent GGUF v3 files. Both store their own tensor at relative
// offset zero; only the first carries model metadata, as with llama-gguf-split.
pub(super) fn shard(index: u16, name: &str) -> Vec<u8> {
    shard_with_tensor(index, name, 1, 0, &f32::from(index).to_le_bytes())
}

fn shard_with_tensor(index: u16, name: &str, width: u64, kind: u32, payload: &[u8]) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.bytes());
    }
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend((3 + u64::from(index == 0)).to_le_bytes());
    for (key, v) in [("split.no", index), ("split.count", 2)] {
        string(&mut b, key);
        b.extend(2u32.to_le_bytes()); // UINT16
        b.extend(v.to_le_bytes());
    }
    string(&mut b, "split.tensors.count");
    b.extend(5u32.to_le_bytes()); // INT32
    b.extend(2i32.to_le_bytes());
    if index == 0 {
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "qwen2");
    }
    string(&mut b, name);
    b.extend(1u32.to_le_bytes());
    b.extend(width.to_le_bytes());
    b.extend(kind.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(payload);
    b
}

#[clumsy_compute_macros::test]
async fn split_gguf_local_set_from_either_part() -> Result<()> {
    let dir = Directory::new()?;
    let first = dir.0.join(FIRST);
    let second = dir.0.join(SECOND);
    fs::write(&first, shard(0, "a"))?;
    fs::write(&second, shard(1, "b"))?;
    fs::write(dir.0.join("tiny-Q8_0.gguf"), b"not part of this set")?;
    for path in [&first, &second] {
        let selected = GgufSplit::select(path.to_str().unwrap()).unwrap();
        let set = selected.acquire(Default::default()).await?;
        assert_eq!(set.files, [first.clone(), second.clone()]);
        assert_eq!(set.tensors, 2);
        assert_eq!(set.resolved_revision, None);
        for (identifier, subfolder) in [
            (path.to_str().unwrap(), ""),
            (dir.0.to_str().unwrap(), path.file_name().unwrap().to_str().unwrap()),
        ] {
            let options = PretrainedOptions {
                subfolder: Some(subfolder.into()),
                ..Default::default()
            };
            let Err(error) = PretrainedSource::resolve(identifier, options).await else {
                panic!("unsupported architecture must be rejected")
            };
            assert!(error.to_string().contains("unsupported GGUF architecture: qwen2"));
        }
    }
    let selected = || {
        GgufSplit::select(second.to_str().unwrap())
            .unwrap()
            .acquire(Default::default())
    };
    fs::write(&first, shard(1, "a"))?;
    assert!(format!("{:#}", selected().await.unwrap_err()).contains("wrong GGUF split.no"));
    fs::write(&first, shard(0, "b"))?;
    assert!(format!("{:#}", selected().await.unwrap_err()).contains("duplicate GGUF tensor"));
    fs::write(&first, shard_with_tensor(0, "a", 1, 0, &[0]))?;
    assert!(format!("{:#}", selected().await.unwrap_err()).contains("extends past end of file"));
    // Q3_K has a defined on-disk extent even though Clumsy has no Q3_K decoder.
    fs::write(&first, shard_with_tensor(0, "a", 256, 11, &[0; 110]))?;
    assert_eq!(selected().await?.tensors, 2);
    fs::write(&first, shard_with_tensor(0, "a", 256, 11, &[0; 109]))?;
    assert!(format!("{:#}", selected().await.unwrap_err()).contains("extends past end of file"));
    fs::remove_file(&first)?;
    assert!(format!("{:#}", selected().await.unwrap_err()).contains(FIRST));
    Ok(())
}
