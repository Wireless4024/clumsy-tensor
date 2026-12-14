use clumsy_nn::*;
use std::{
    fs,
    io::Read,
    path::PathBuf,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-nn-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[clumsy_compute_macros::test]
async fn state_and_model_replacement_preserve_open_readers() -> Result<()> {
    let directory = Directory::new()?;
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::from_slice(&[1f32], &[1])?)?;
    let recipe = ModelSpec::new(builtin::Identity.spec()?, DType::F32);
    for model in [false, true] {
        let path = directory.0.join(if model {
            "model.safetensors"
        } else {
            "state.safetensors"
        });
        store.get_mutable("weight")?.fill(1f32).await?;
        if model {
            recipe.save_with_state(&store, &path).await?;
        } else {
            store.save(&path).await?;
        }
        let mut retained = fs::File::open(&path)?;
        store.get_mutable("weight")?.fill(2f32).await?;
        if model {
            recipe.save_with_state(&store, &path).await?;
        } else {
            store.save(&path).await?;
        }
        let mut old_bytes = Vec::new();
        retained.read_to_end(&mut old_bytes)?;
        let current_bytes = fs::read(&path)?;
        let old = safetensors::SafeTensors::deserialize(&old_bytes)?;
        let current = safetensors::SafeTensors::deserialize(&current_bytes)?;
        assert_eq!(old.tensor("weight")?.data(), 1f32.to_le_bytes());
        assert_eq!(current.tensor("weight")?.data(), 2f32.to_le_bytes());
    }
    assert_eq!(fs::read_dir(&directory.0)?.count(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn failed_replacement_preserves_destination_and_removes_its_temporary_file() -> Result<()> {
    let directory = Directory::new()?;
    let destination = directory.0.join("destination");
    fs::create_dir(&destination)?;
    fs::write(destination.join("retained"), b"existing content")?;
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::from_slice(&[1f32], &[1])?)?;
    assert!(store.save(&destination).await.is_err());
    assert_eq!(fs::read(destination.join("retained"))?, b"existing content");
    assert_eq!(fs::read_dir(&directory.0)?.count(), 1);
    Ok(())
}
