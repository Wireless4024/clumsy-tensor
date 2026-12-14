use super::*;

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn preparation_is_model_only_and_reports_physical_source_bytes() -> Result<()> {
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let progress = clumsy_transformer::progress::LoadProgress::default();
        let source = PretrainedSource::resolve(
            fixture(name).to_str().unwrap(),
            PretrainedOptions {
                progress: Some(progress.clone()),
                ..Default::default()
            },
        )
        .await?;
        let prepared = source.prepare().await?;
        let archive = clumsy_nn::SourceArchive::open(fixture(name)).await?;
        assert_eq!(
            prepared.weight_bytes,
            archive
                .tensors()
                .values()
                .map(|tensor| tensor.length as u64)
                .sum::<u64>()
        );
        assert_eq!(prepared.tensors, archive.tensors().len());
        assert_eq!(prepared.weight_files, archive.shards().len());
        assert!(
            source.load_chat_tokenizer().await.is_err(),
            "model preparation does not require chat assets"
        );
        let status = progress.snapshot();
        assert!(status.weights.is_empty());
        assert!(status.allocated_weight_bytes.is_empty());
        assert_eq!(status.total_groups, 0);
        assert_eq!(archive.stats().payload_bytes, 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn preparation_rejects_generation_metadata_before_opening_weights() -> Result<()> {
    let directory = Directory::new()?;
    fs::copy(fixture("smollm3").join("config.json"), directory.0.join("config.json"))?;
    fs::write(directory.0.join("generation_config.json"), r#"{"eos_token_id":999999}"#)?;
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let source = PretrainedSource::resolve(
        directory.0.to_str().unwrap(),
        PretrainedOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await?;
    assert!(
        source
            .prepare()
            .await
            .unwrap_err()
            .to_string()
            .contains("outside the vocabulary")
    );
    assert!(
        progress
            .snapshot()
            .assets
            .iter()
            .all(|asset| !asset.name.contains("safetensors"))
    );
    Ok(())
}
