use super::*;
use crate::{
    FileBacking,
    Tensor,
    TensorMut,
};
use std::{
    path::PathBuf,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn queued_file_write_progresses_under_renewed_reads() -> Result<()> {
    clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::Poll)
        .build()?
        .block_on(async {
            let directory = Directory(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../target/transfer-fairness")
                    .join(format!(
                        "{}-{}",
                        std::process::id(),
                        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
                    )),
            );
            std::fs::create_dir_all(&directory.0)?;
            let input_path = directory.0.join("read.data");
            let output_path = directory.0.join("write.data");
            std::fs::write(&input_path, [7u8; 64])?;
            let input = clumsy_runtime::fs::File::open(&input_path).await?;
            let backing = FileBacking::new(input.clone(), input.metadata().await?, Rc::new(()))?;
            let output = clumsy_runtime::fs::File::create(&output_path).await?;
            let source = Tensor::from_vec(vec![9u8; 64], &[64])?;
            let range = source.lease_read_bytes(std::slice::from_ref(&(0..64)))?;
            let queue = TransferQueue::new(
                &[Device::Cpu],
                TransferLimits {
                    jobs: 2,
                    retained_bytes: 128,
                    staging_bytes: 64,
                    staging_slots: 1,
                },
            )?;
            assert_eq!(&*queue.file_io_stats(), &[clumsy_runtime::fs::IoStats::default()]);
            assert!(queue.0.copies[0].buffers.registered().is_none());
            let held = queue.0.copies[0].slots.acquire().await;
            let started = Rc::new(Cell::new(false));
            let reads = Rc::new(Cell::new(0usize));
            let reads_at_write = Rc::new(Cell::new(None));
            let writer = {
                let copy = queue.clone();
                let started = started.clone();
                let reads = reads.clone();
                let reads_at_write = reads_at_write.clone();
                queue.reserve(64)?.spawn(async move {
                    started.set(true);
                    copy.download_file(&range, &output, 0).await?;
                    reads_at_write.set(Some(reads.get()));
                    Ok(())
                })
            };
            while !started.get() {
                clumsy_runtime::yield_now().await;
            }
            // The writer is waiting on the occupied real staging slot. Renew
            // reads on this task without yielding between one completion and
            // the next acquisition, including before the notified writer polls.
            let reader = queue.reserve(64)?;
            drop(held);
            for _ in 0..32 {
                let target = TensorMut::full(0u8, &[64], &Device::Cpu).await?;
                // SAFETY: exact U8 bytes into a private complete destination.
                let destination = unsafe { target.lease_write_bytes(0..64)? };
                queue.upload_stored(vec![backing.region(0, 64)?], destination).await?;
                assert_eq!(target.to_tensor().as_slice::<u8>()?, [7u8; 64]);
                reads.set(reads.get() + 1);
            }
            drop(reader);
            writer.await?.into_result()?;
            assert_eq!(std::fs::read(&output_path)?, [9u8; 64]);
            assert_eq!(
                (queue.jobs(), queue.retained_bytes(), queue.peak_staging_slots()),
                (0, 0, 1)
            );
            let io = queue.file_io_stats();
            assert_eq!((io[0].worker.reads, io[0].worker.writes), (32, 1));
            println!(
                "TRANSFER_FAIRNESS reads_before_write={} reads={} writes={} peak_slots={}",
                reads_at_write.get().unwrap(),
                io[0].worker.reads,
                io[0].worker.writes,
                queue.peak_staging_slots()
            );
            assert!(
                reads_at_write.get().unwrap() <= 1,
                "an already queued write must receive the next staging slot despite renewed reads"
            );
            Ok(())
        })
}
