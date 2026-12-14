//! Opt-in comparison of current public APIs with identical payload/completion.
use clumsy_tensor::{
    Device,
    Result,
    TensorMut,
    Upload,
    upload_many,
};
use std::{
    task::{
        Context,
        Poll,
        Waker,
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Serial,
    Joined,
    Scatter,
    Packed,
}
const MODES: [Mode; 4] = [Mode::Serial, Mode::Joined, Mode::Scatter, Mode::Packed];

struct Case {
    destinations: Box<[TensorMut]>,
    sources: [Box<[u8]>; 5],
    packed: TensorMut,
    packed_host: Box<[u8]>,
}
impl Case {
    async fn new(device: &Device, lanes: usize, capacity: usize) -> Result<Self> {
        let lengths = [
            4 * lanes * capacity.div_ceil(16),
            8 * lanes,
            4 * lanes,
            24 * lanes,
            8 * lanes,
        ];
        let sources = lengths.map(|len| vec![0; len].into_boxed_slice());
        let mut destinations = Vec::with_capacity(lengths.len());
        for source in &sources {
            destinations.push(TensorMut::from_slice_on(source, &[source.len()], device).await?);
        }
        let packed_host = vec![0; lengths.into_iter().sum()].into_boxed_slice();
        let packed = TensorMut::from_slice_on(&packed_host, &[packed_host.len()], device).await?;
        Ok(Self {
            destinations: destinations.into_boxed_slice(),
            sources,
            packed,
            packed_host,
        })
    }
    fn change_sources(&mut self, seed: u8) {
        for (region, source) in self.sources.iter_mut().enumerate() {
            for (index, byte) in source.iter_mut().enumerate() {
                *byte = (index as u8)
                    .wrapping_mul(73)
                    .wrapping_add((region as u8).wrapping_mul(17))
                    .wrapping_add(seed);
            }
        }
    }
    async fn update(&mut self, mode: Mode) -> Result<()> {
        match mode {
            Mode::Serial => {
                for (destination, source) in self.destinations.iter_mut().zip(&self.sources) {
                    destination.set_slice(source).await?;
                }
            }
            Mode::Joined => {
                futures_util::future::try_join_all(
                    self.destinations
                        .iter_mut()
                        .zip(&self.sources)
                        .map(|(destination, source)| destination.set_slice(source)),
                )
                .await?;
            }
            Mode::Scatter => {
                let mut descriptors = self
                    .destinations
                    .iter_mut()
                    .zip(&self.sources)
                    .map(|(destination, source)| Upload::new(destination, source))
                    .collect::<Result<Box<[_]>>>()?;
                upload_many(&mut descriptors).await?;
            }
            Mode::Packed => {
                let mut offset = 0;
                for source in &self.sources {
                    self.packed_host[offset..offset + source.len()].copy_from_slice(source);
                    offset += source.len();
                }
                self.packed.set_slice(&self.packed_host).await?;
            }
        }
        Ok(())
    }
    async fn verify(&self, mode: Mode) -> Result<()> {
        if matches!(mode, Mode::Packed) {
            let actual = self.packed.to_device(&Device::Cpu).await?;
            let actual = actual.as_slice::<u8>()?;
            let mut offset = 0;
            for source in &self.sources {
                assert_eq!(&actual[offset..offset + source.len()], source.as_ref());
                offset += source.len();
            }
        } else {
            for (destination, source) in self.destinations.iter().zip(&self.sources) {
                assert_eq!(
                    destination.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
                    source.as_ref()
                );
            }
        }
        Ok(())
    }
}
fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) * 0.5
}

#[clumsy_tensor::test]
#[ignore = "opt-in matched upload latency experiment; set CLUMSY_DEVICE and supplied DATA images"]
async fn compare_existing_allocation_upload_boundaries() -> Result<()> {
    let device = Device::from_env()?;
    println!(
        "UPLOAD_TIMING_DEVICE {device:?} completion={:?}",
        device.completion_mode()
    );
    const ROUNDS: usize = 8;
    const REPETITIONS: usize = 32;
    for (lanes, capacity) in [(1, 2048), (4, 32768), (32, 16384)] {
        let mut case = Case::new(&device, lanes, capacity).await?;
        let bytes = case.packed_host.len();
        for mode in MODES {
            for _ in 0..12 {
                case.update(mode).await?;
            }
        }
        let mut samples = [[0f64; ROUNDS]; 4];
        for round in 0..ROUNDS {
            let order = if round % 2 == 0 { [0, 1, 2, 3] } else { [3, 2, 1, 0] };
            for index in order {
                let mode = MODES[index];
                case.change_sources((11 * (index + 1) + 7 * round) as u8);
                // Includes CPU packing, grants, temporary native allocations,
                // submission, completion and cleanup required by each API.
                let start = Instant::now();
                for _ in 0..REPETITIONS {
                    case.update(mode).await?;
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / REPETITIONS as f64;
                samples[index][round] = us;
                case.verify(mode).await?;
                println!("UPLOAD_TIMING_ROUND bytes={bytes} round={round} mode={mode:?} completion_us={us:.3}");
            }
        }
        for (index, mode) in MODES.into_iter().enumerate() {
            let mut means = samples[index];
            let us = median(&mut means);
            println!(
                "UPLOAD_TIMING_MEDIAN bytes={bytes} mode={mode:?} completion_us={us:.3} rounds={ROUNDS} repetitions={REPETITIONS}"
            );
        }
        // Separate observation pass: an extra manual poll and two clock reads
        // must not change the short completion benchmark above. This measures
        // first-poll cost, not total submission cost: Serial may submit just one.
        for (index, mode) in MODES.into_iter().enumerate() {
            let mut first_poll = [0f64; ROUNDS];
            let mut pending = 0;
            for (round, sample) in first_poll.iter_mut().enumerate() {
                case.change_sources((101 + 11 * index + 7 * round) as u8);
                {
                    let mut future = std::pin::pin!(case.update(mode));
                    let start = Instant::now();
                    let result = future.as_mut().poll(&mut Context::from_waker(Waker::noop()));
                    *sample = start.elapsed().as_secs_f64() * 1e6;
                    match result {
                        Poll::Ready(result) => result?,
                        Poll::Pending => {
                            pending += 1;
                            future.await?;
                        }
                    }
                }
                case.verify(mode).await?;
            }
            println!(
                "UPLOAD_FIRST_POLL bytes={bytes} mode={mode:?} median_us={:.3} pending={pending}/{ROUNDS}",
                median(&mut first_poll)
            );
        }
    }
    Ok(())
}
