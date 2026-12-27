//! Tie the typed public cases to the complete build, published receipt and embedded SPIR-V.
use super::*;
use std::collections::BTreeMap;

pub(super) type Routes<K = &'static str> = BTreeMap<K, &'static str>;

// Running the inventory tests must not silently miss an entire new family.
#[test]
fn inventory_families() {
    use clumsy_kernels::*;
    let covered = [
        &UNARY,
        &DATA,
        &NN,
        &OPTIM,
        &REDUCE,
        &INDEXING,
        &CONV,
        &BINARY,
        &TERNARY,
        &GGML,
        &TRANSFORMER,
    ];
    assert_eq!(
        MODULES.iter().map(|m| m.name()).collect::<Vec<_>>(),
        covered.map(Module::name)
    );
}

pub(super) fn verify<K: Ord + std::borrow::Borrow<str> + std::fmt::Debug>(
    module: &clumsy_kernels::Module,
    mut routes: Routes<K>,
    unavailable: &[&str],
    mut excluded: Routes<K>,
) -> Result<()> {
    use serde_json::Value;
    use sha2::{
        Digest,
        Sha256,
    };
    use std::path::Path;

    let family = module.name();
    let inventory: Value = serde_json::from_slice(&std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../target/kernels/spirv/{family}/out/shader-inventory.json")),
    )?)?;
    assert_eq!(inventory["selection"], "all-generated", "filtered shader inventory");
    let bundle = std::env::var("CLUMSY_KERNEL_BUNDLE")?;
    let receipt: Value = serde_json::from_slice(&std::fs::read(
        Path::new(&bundle).join(format!("{family}.portable-u32-f32.receipt.json")),
    )?)?;
    assert_eq!(receipt["module"], family);
    let shaders = clumsy_kernels::catalogue::with_variant(module, clumsy_wgpu_backend::KEY, |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .unwrap_or_else(|| panic!("missing {family} shaders"));
    let sha: String = Sha256::digest(shaders.spirv.expect("SPIR-V coverage requires a SPIR-V archive"))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(receipt["spirv_archive_sha256"], sha, "wrong {family} archive embedded");
    let generated = inventory["entries"].as_array().unwrap();
    let published = receipt["entries"].as_array().unwrap();
    let mut totals = BTreeMap::new();
    let mut missing = Vec::new();
    let exclusions = excluded.len();
    let mut compiled = Vec::new();
    for entry in generated {
        let name = entry["entry"].as_str().unwrap();
        if entry["status"] == "unavailable-packet" {
            assert_eq!(entry["reason"], "packet has no ShaderArg form", "{entry}");
            missing.push(name);
            continue;
        }
        if entry["status"] == "excluded" {
            let reason = entry["reason"].as_str().unwrap();
            assert_eq!(entry["exclusion"], reason, "{entry}");
            assert_eq!(excluded.remove(name), Some(reason), "unexpected exclusion: {name}");
            continue;
        }
        assert_eq!(entry["status"], "compiled", "failed or unexpected status: {entry}");
        compiled.push(entry);
        let route = routes
            .remove(name)
            .unwrap_or_else(|| panic!("unclassified or duplicate entry: {name}"));
        *totals.entry(route).or_insert(0) += 1;
    }
    assert!(routes.is_empty(), "missing generated entries: {routes:?}");
    assert_eq!(missing, unavailable, "{family}: unavailable packets");
    assert!(excluded.is_empty(), "missing exclusions: {excluded:?}");
    assert_eq!(compiled.len(), published.len());
    assert_eq!(published.len(), shaders.entries.len());
    for ((source, row), embedded) in compiled.iter().zip(published).zip(shaders.entries) {
        assert_eq!(source["entry"], embedded.name);
        assert_eq!(row["entry"], embedded.name);
        let records = &source["records"];
        assert_eq!(
            records.as_array().unwrap().len(),
            embedded.records.len(),
            "{}",
            embedded.name
        );
        assert_eq!(
            row["records"].as_array().unwrap().len(),
            embedded.records.len(),
            "{}",
            embedded.name
        );
        for (index, record) in row["records"].as_array().unwrap().iter().enumerate() {
            assert_eq!(
                record["requirements"], records[index],
                "{} record {index}",
                embedded.name
            );
        }
    }
    eprintln!(
        "{family} spirv_sha256={sha} compiled={} unavailable={missing:?} excluded={exclusions} {totals:?}",
        compiled.len()
    );
    Ok(())
}

pub(super) async fn exact(cpu: &Tensor, gpu: &Tensor, owner: &Device) -> Result<()> {
    assert!(gpu.device().same_device(&owner.as_ref()));
    assert_eq!(cpu.shape(), gpu.shape());
    assert_eq!(cpu.dtype(), gpu.dtype());
    assert_eq!(to_le_bytes(cpu).await?, to_le_bytes(gpu).await?);
    Ok(())
}

pub(super) async fn compare(actual: &Tensor, expected: &Tensor, owner: &Device, gradient: bool) -> Result<()> {
    assert!(actual.device().same_device(&owner.as_ref()));
    assert_eq!(actual.dtype(), expected.dtype());
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    let actual = actual.detach().to_device(&Device::Cpu).await?;
    let expected = expected.detach();
    let tolerance = match actual.dtype() {
        DType::F64 => 2e-8,
        DType::F32 if gradient => 3e-6,
        DType::F32 | DType::BF16 | DType::F16 => 1e-3,
        _ => {
            assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
            return Ok(());
        }
    };
    if matches!(actual.dtype(), DType::BF16 | DType::F16) {
        let a = narrow_words(&actual).await?;
        let b = narrow_words(&expected).await?;
        if a.iter().zip(b).all(|(&x, y)| narrow_ulps(x, y) <= 1) {
            return Ok(());
        }
    }
    let a = actual.to_dtype(DType::F64).await?;
    let b = expected.to_dtype(DType::F64).await?;
    for (i, (&x, &y)) in a.as_slice::<f64>()?.iter().zip(b.as_slice::<f64>()?.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tolerance * y.abs().max(1.),
            "gradient={gradient} [{i}] {x} vs CPU {y}"
        );
    }
    Ok(())
}

// Exercise both overwrite and accumulation with independently offset, stepped seeds.
pub(super) async fn stepped_seeds(expected: &Tensor, owner: &Device) -> Result<[(Tensor, Tensor); 2]> {
    let n = expected.numel();
    let data: Vec<_> = (0..2 * n + 2).map(|i| (i % 11) as f32 - 4.).collect();
    let seed = Tensor::from_slice(&data, &[data.len()])?
        .to_dtype(expected.gradient_spec().unwrap().dtype())
        .await?;
    let moved = seed.to_device(owner).await?;
    let shape = expected.shape();
    let strides: Vec<_> = DynLayout::contiguous(&shape)?.strides().map(|s| s * 2).collect();
    let layout = DynLayout::strided(&shape, &strides)?;
    let pair = |offset| -> Result<_> { Ok((seed.view(layout.clone(), offset)?, moved.view(layout.clone(), offset)?)) };
    Ok([pair(1)?, pair(2)?])
}
