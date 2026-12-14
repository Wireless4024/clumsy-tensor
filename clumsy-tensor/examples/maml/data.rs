//! Offline, integrity-checked Omniglot pack and deterministic episodic sampling.
use super::{
    Episode,
    Random,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::{
    Result,
    Tensor,
};
use serde_json::{
    Value,
    json,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    collections::HashSet,
    path::Path,
};

const CLASSES: usize = 1623;
const PER_CLASS: usize = 20;
const SIDE: usize = 28;
const PIXELS: usize = SIDE * SIDE;
const HEADER: usize = 24;
pub struct Omniglot {
    pixels: Vec<u8>,
    classes: Vec<Value>,
    pub manifest_sha256: String,
}
fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}
fn validate_pack(bytes: &[u8], expected_hash: &str) -> Result<()> {
    ensure!(
        bytes.len() == HEADER + CLASSES * PER_CLASS * PIXELS,
        "Omniglot pixel byte count"
    );
    ensure!(&bytes[..8] == b"OMNI28V1", "Omniglot pixel format");
    for (i, want) in [CLASSES, PER_CLASS, SIDE, SIDE].iter().enumerate() {
        let offset = 8 + 4 * i;
        let actual = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
        ensure!(actual as usize == *want, "Omniglot header dimension");
    }
    ensure!(sha256(bytes) == expected_hash, "Omniglot pixel checksum mismatch");
    Ok(())
}
fn rotate(y: usize, x: usize, turns: usize) -> usize {
    match turns {
        0 => y * SIDE + x,
        1 => x * SIDE + (SIDE - 1 - y),
        2 => (SIDE - 1 - y) * SIDE + (SIDE - 1 - x),
        3 => (SIDE - 1 - x) * SIDE + y,
        _ => unreachable!("quarter turns"),
    }
}
impl Omniglot {
    pub fn load(root: &Path) -> Result<Self> {
        let manifest_path = root.join("manifest.json");
        ensure!(
            std::fs::metadata(&manifest_path)
                .context("prepare Omniglot with tools/prepare-higher-order-data.py")?
                .len()
                < 16 * 1024 * 1024,
            "oversized manifest"
        );
        let manifest_bytes = std::fs::read(&manifest_path)?;
        let manifest_sha256 = sha256(&manifest_bytes);
        ensure!(
            manifest_sha256 == std::fs::read_to_string(root.join("manifest.sha256"))?.trim(),
            "Omniglot manifest checksum mismatch"
        );
        let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
        ensure!(
            manifest["format"] == "OMNI28V1" && manifest["protocol"] == "maml-class-1100-100-423-v1",
            "unsupported Omniglot protocol"
        );
        ensure!(
            manifest["preprocess"] == "gray-u8-lanczos28-invert-at-load-v1",
            "unsupported preprocessing"
        );
        ensure!(
            manifest["class_count"] == CLASSES
                && manifest["images_per_class"] == PER_CLASS
                && manifest["height"] == SIDE
                && manifest["width"] == SIDE,
            "invalid manifest dimensions"
        );
        let classes = manifest["classes"].as_array().context("class manifest array")?.clone();
        ensure!(classes.len() == CLASSES, "class manifest length");
        let mut keys = HashSet::new();
        let mut counts = [0usize; 3];
        for (i, class) in classes.iter().enumerate() {
            ensure!(
                class["id"].as_u64() == Some(i as u64),
                "class IDs must match packed order"
            );
            let key = class["key"].as_str().context("class key")?;
            ensure!(keys.insert(key.to_owned()), "duplicate class key");
            let split = match class["split"].as_str() {
                Some("train") => 0,
                Some("validation") => 1,
                Some("test") => 2,
                _ => anyhow::bail!("invalid class split"),
            };
            counts[split] += 1;
            let images = class["images"].as_array().context("image names")?;
            let mut names = HashSet::new();
            ensure!(images.len() == PER_CLASS, "class must contain 20 images");
            for image in images {
                let name = image.as_str().context("image name")?;
                ensure!(
                    name.starts_with(&format!("{key}/")) && names.insert(name),
                    "invalid/duplicate image identity"
                );
            }
        }
        ensure!(counts == [1100, 100, 423], "class split counts mismatch");
        let pack_path = root.join("images.bin");
        ensure!(
            std::fs::metadata(&pack_path)?.len() == (HEADER + CLASSES * PER_CLASS * PIXELS) as u64,
            "pixel file size mismatch"
        );
        let pixels = std::fs::read(&pack_path)?;
        validate_pack(&pixels, manifest["images_sha256"].as_str().context("pixel hash")?)?;
        Ok(Self {
            pixels,
            classes,
            manifest_sha256,
        })
    }
    pub fn episode(&self, split: &str, shots: usize, queries: usize, rng: &mut Random) -> Result<Episode> {
        ensure!(
            shots > 0 && queries > 0 && shots <= PER_CLASS && queries <= PER_CLASS - shots,
            "support/query must be positive and total at most 20"
        );
        ensure!(matches!(split, "train" | "validation" | "test"), "unknown split");
        let mut classes = self
            .classes
            .iter()
            .enumerate()
            .filter_map(|(id, c)| (c["split"] == split).then_some(id))
            .collect::<Vec<_>>();
        rng.shuffle(&mut classes);
        classes.truncate(5);
        ensure!(classes.len() == 5, "not enough classes");
        let mut support = Vec::new();
        let mut query = Vec::new();
        for (label, &class) in classes.iter().enumerate() {
            let mut images = (0..PER_CLASS).collect::<Vec<_>>();
            rng.shuffle(&mut images);
            let turns = rng.index(4);
            for &image in &images[..shots] {
                support.push([class, image, turns, label]);
            }
            for &image in &images[shots..shots + queries] {
                query.push([class, image, turns, label]);
            }
        }
        rng.shuffle(&mut support);
        rng.shuffle(&mut query);
        let support_keys = support.iter().map(|r| (r[0], r[1])).collect::<HashSet<_>>();
        ensure!(
            support_keys.len() == 5 * shots && query.iter().all(|r| !support_keys.contains(&(r[0], r[1]))),
            "support/query overlap"
        );
        let convert = |records: &[[usize; 4]]| -> Result<(Tensor, Tensor)> {
            let mut pixels = Vec::with_capacity(records.len() * PIXELS);
            let mut labels = Vec::with_capacity(records.len());
            for &[class, image, turns, label] in records {
                let start = HEADER + (class * PER_CLASS + image) * PIXELS;
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        pixels.push((255 - self.pixels[start + rotate(y, x, turns)]) as f64 / 255.);
                    }
                }
                labels.push(label as u32);
            }
            Ok((
                Tensor::from_slice(&pixels, &[records.len(), 1, SIDE, SIDE])?,
                Tensor::from_slice(&labels, &[records.len()])?,
            ))
        };
        let (support_x, support_y) = convert(&support)?;
        let (query_x, query_y) = convert(&query)?;
        Ok(Episode {
            support_x,
            support_y,
            query_x,
            query_y,
            identity: json!({"split":split,"classes":classes,"record_columns":["class_id","image_index","quarter_turns_ccw","local_label"],"support":support,"query":query}),
        })
    }
    pub fn check_contracts(&self) -> Result<Value> {
        ensure!(
            self.episode("train", 0, 15, &mut Random(1)).is_err(),
            "zero-shot request accepted"
        );
        ensure!(
            self.episode("train", 6, 15, &mut Random(1)).is_err(),
            "overlapping episode size accepted"
        );
        ensure!(
            self.episode("unknown", 1, 15, &mut Random(1)).is_err(),
            "invalid split accepted"
        );
        ensure!(
            validate_pack(&self.pixels[..self.pixels.len() - 1], "").is_err(),
            "truncated pack accepted"
        );
        ensure!(
            validate_pack(&self.pixels, "bad-checksum").is_err(),
            "wrong checksum accepted"
        );
        for turns in 0..4 {
            let indices = (0..PIXELS)
                .map(|i| rotate(i / SIDE, i % SIDE, turns))
                .collect::<HashSet<_>>();
            ensure!(
                indices.len() == PIXELS && indices.iter().all(|&i| i < PIXELS),
                "rotation is not a permutation"
            );
            for i in 0..PIXELS {
                let j = rotate(i / SIDE, i % SIDE, turns);
                ensure!(rotate(j / SIDE, j % SIDE, (4 - turns) % 4) == i, "rotation inverse");
            }
        }
        for split in ["train", "validation", "test"] {
            for shots in [1, 5] {
                let a = self.episode(split, shots, 15, &mut Random(73))?;
                let b = self.episode(split, shots, 15, &mut Random(73))?;
                ensure!(a.identity == b.identity, "episode seed is not reproducible");
                ensure!(
                    a.support_x.numel() == 5 * shots * PIXELS && a.query_x.numel() == 75 * PIXELS,
                    "episode tensor size"
                );
            }
        }
        Ok(
            json!({"classes":CLASSES,"images":CLASSES*PER_CLASS,"splits":[1100,100,423],"manifest_sha256":self.manifest_sha256,
            "contracts":"checksum, dimensions, class IDs, splits, disjointness, rotations, determinism and rejected requests passed"}),
        )
    }
}
