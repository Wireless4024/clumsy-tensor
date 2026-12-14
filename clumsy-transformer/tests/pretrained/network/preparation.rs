use super::*;

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn preparation_acquires_pinned_assets_and_rechecks_cache_without_network() -> Result<()> {
    for runtime in [HubRuntime::Owned, HubRuntime::CurrentTokio] {
        let directory = Directory::new()?;
        let hub = MockHub::new()?;
        current_tokio(async {
            let mut options = hub.options(&directory.0);
            options.hub_runtime = runtime;
            options.local_files_only = true;
            assert!(
                PretrainedSource::resolve("clumsy-test/smollm3", options.clone())
                    .await
                    .is_err()
            );
            assert!(hub.requests.lock().unwrap().is_empty());
            let progress = clumsy_transformer::progress::LoadProgress::default();
            options.local_files_only = false;
            options.progress = Some(progress.clone());
            let source = PretrainedSource::resolve("clumsy-test/smollm3", options.clone()).await?;
            source.load_chat_tokenizer().await?;
            let prepared = source.prepare().await?;
            assert_eq!(prepared.resolved_revision.as_deref(), Some(COMMIT));
            assert_eq!(prepared.weight_files, 1);
            assert!(prepared.weight_bytes > 0);
            let status = progress.snapshot();
            assert!(status.weights.is_empty());
            assert!(status.allocated_weight_bytes.is_empty());
            assert!(
                status
                    .assets
                    .iter()
                    .any(|asset| asset.name.ends_with("model.safetensors") && asset.state == AssetState::Ready)
            );
            let requests = hub.requests.lock().unwrap().clone();
            assert!(
                requests
                    .iter()
                    .any(|(method, path)| method == "GET" && path.ends_with("model.safetensors"))
            );
            for (_, path) in requests.iter().filter(|(_, path)| !path.ends_with("config.json")) {
                assert!(path.contains(&format!("/resolve/{COMMIT}/nested/text/")), "{path}");
            }
            options.local_files_only = true;
            options.progress = None;
            let cached = PretrainedSource::resolve("clumsy-test/smollm3", options).await?;
            cached.load_chat_tokenizer().await?;
            let again = cached.prepare().await?;
            assert_eq!(again.weight_bytes, prepared.weight_bytes);
            assert_eq!(
                *hub.requests.lock().unwrap(),
                requests,
                "cache inspection must send no requests"
            );
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn preparation_auth_failure_and_cancelled_weight_lookup_are_retryable() -> Result<()> {
    let directory = Directory::new()?;
    let mut hub = MockHub::new()?;
    current_tokio(async {
        let mut options = hub.options(&directory.0);
        options.hub_runtime = HubRuntime::CurrentTokio;
        let source = PretrainedSource::resolve("clumsy-test/smollm3", options).await?;
        hub.mode.store(2, Ordering::SeqCst);
        let error = source.prepare().await.unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<hf_hub::HFError>(),
                Some(hf_hub::HFError::AuthRequired { .. })
            ),
            "{error:#}"
        );
        hub.mode.store(1, Ordering::SeqCst);
        match select(Box::pin(source.prepare()), Box::pin(hub.stalled.take().unwrap())).await {
            Either::Left(_) => panic!("weight acquisition must remain stalled"),
            Either::Right((observed, pending)) => {
                observed?;
                drop(pending);
            }
        }
        hub.mode.store(0, Ordering::SeqCst);
        assert!(
            source.prepare().await?.weight_bytes > 0,
            "retry must finish while the abandoned response stays blocked"
        );
        Ok(())
    })
}
