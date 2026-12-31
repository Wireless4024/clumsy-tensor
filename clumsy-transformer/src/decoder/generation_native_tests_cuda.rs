use super::*;
use clumsy_gpu_driver::{
    Buffer,
    Cuda,
    Module,
    Stream,
};
use std::rc::Rc;

fn producer_gate(stream: &Rc<Stream<Cuda>>, module: &Module<Cuda>, output: &mut Buffer<Cuda, u32>) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = output.device_ptr_mut(stream)?;
    let mut iterations = 40_000_000u32;
    let mut seed = 17u32;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    // SAFETY: the explicit test fixture has the (u32*, u32, u32) ABI, one
    // thread writes the retained output, and all arguments outlive submission.
    let code = unsafe {
        stream.context().api().cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    ensure!(code == 0, "producer gate launch failed: {code}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model plus explicit CUDA completion cubin: see MANUAL_TESTS.md"]
async fn submitted_dma_survives_reset_and_owner_cancellation_then_retires() -> Result<()> {
    let device = Device::cuda_with_options(
        0,
        clumsy_tensor::DeviceOptions {
            completion: clumsy_tensor::CompletionMode::Cooperative,
        },
    )?;
    let Device::Cuda(native) = &device else { unreachable!() };
    let observer = Rc::downgrade(native.context());
    // SAFETY: explicitly selected test cubin; producer_gate documents its ABI.
    let module = unsafe {
        Module::<Cuda>::load(
            native.context(),
            std::fs::read(std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?)?,
        )?
    };
    let mut output = native.stream().clone_htod(&[0u32])?;
    let model = crate::smollm::smollm3::Model::load(fixture("smollm3"), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    let config = DecoderConfig {
        max_seq_len: 16,
        block_size: 2,
        cache_mode: CacheMode::Host,
        ..Default::default()
    };
    let expected = {
        let mut reference = TokenDecoder::new(&model, config).await?;
        reference
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(1), U24::new(4)],
            }])
            .await?;
        reference.download(0).await?;
        checkpoint_bytes(reference.lanes[0].checkpoint.as_ref().unwrap())?
    };
    let mut retirement = None;
    for cancel_owner in [false, true] {
        let mut decoder = TokenDecoder::new(&model, config).await?;
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(1), U24::new(4)],
            }])
            .await?;
        let queue = crate::decoder::CacheState::storage(&decoder.cache).transfer_queue()?;
        assert_eq!(queue.peak_staging_slots(), 0);
        device.synchronize().await?;
        producer_gate(native.stream(), &module, &mut output)?;
        let mut producer_end = native.context().new_event(false)?;
        producer_end.record(native.stream())?;
        let job = decoder.begin_download(0).await?;
        for _ in 0..10000 {
            if queue.peak_staging_slots() > 0 {
                break;
            }
            clumsy_runtime::yield_now().await;
        }
        assert!(queue.peak_staging_slots() > 0 && !job.is_finished());
        assert!(
            !producer_end.query()?,
            "qualification must observe submitted DMA behind a pending producer"
        );
        let pool = decoder.pool.clone();
        let references = || (0..pool.capacity()).map(|slot| pool.references(slot)).sum::<usize>();
        if cancel_owner {
            retirement = Some(crate::decoder::CacheState::storage(&decoder.cache).transfer_retirement());
            decoder.reset(0)?;
            drop(job);
            drop(decoder);
            assert!(
                references() > 0,
                "submitted source pages must stay owned after decoder drop"
            );
            queue.idle().await;
            assert_eq!(references(), 0);
        } else {
            decoder.reset(0)?;
            assert!(decoder.usage().live_references > 0);
            decoder
                .append(&[LaneInput {
                    lane: 0,
                    tokens: &[U24::new(3), U24::new(5)],
                }])
                .await?;
            let saved = job.await?.into_result()?;
            assert_eq!(saved.tokens(), [U24::new(1), U24::new(4)]);
            assert_eq!(checkpoint_bytes(&saved.checkpoint)?, expected);
            assert!(decoder.publish_download(saved).is_err());
            assert_eq!(decoder.lanes[0].tokens, [U24::new(3), U24::new(5)]);
            decoder.reset(0)?;
            assert_eq!(decoder.usage().live_references, 0);
            drop(decoder);
        }
        assert_eq!(queue.jobs(), 0);
        assert_eq!(queue.retained_bytes(), 0);
        assert!(queue.stats().device_to_host_bytes > 0);
        println!(
            "HOST_DMA_RESET cancel_owner={cancel_owner} copied={} peak_jobs={} peak_slots={}",
            queue.stats().device_to_host_bytes,
            queue.peak_jobs(),
            queue.peak_staging_slots()
        );
    }
    device.synchronize().await?;
    drop(model);
    drop(output);
    drop(module);
    drop(device);
    assert!(
        observer.upgrade().is_some(),
        "retirement still owns the transfer execution context"
    );
    retirement.unwrap().finish().await;
    assert!(
        observer.upgrade().is_none(),
        "completed retirement must release the final native context"
    );
    Ok(())
}
