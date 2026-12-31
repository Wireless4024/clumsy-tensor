//! Request backing in addition to the resident model check, before weight upload.
use crate::ResidentOptions;
use anyhow::ensure;
use clumsy_nn::{
    Device,
    Placement,
    Result,
    resource::{
        Arena,
        Bundle,
        Phase,
        add,
    },
};

pub(crate) fn validate_workspace(bytes: u64) -> Result<()> {
    ensure!(
        bytes <= isize::MAX as u64,
        "speech workspace exceeds addressable extent"
    );
    Ok(())
}

pub(crate) enum Residency<'a> {
    Single(&'a str),
    /// The generator is already resident at codec load time.
    Streaming(&'a Bundle),
}

/// Models declare their own simultaneous working sets, in bytes.
pub(crate) enum SpeechWork<'a> {
    Recognition {
        architecture: &'a str,
        frontend: u64,
        encoder: u64,
        decoder: u64,
    },
    Synthesis {
        residency: Residency<'a>,
        work: u64,
        output: u64,
        upload: u64,
    },
}

impl SpeechWork<'_> {
    pub(crate) fn admit(
        self,
        placement: &Placement,
        device: &Device,
        load: &ResidentOptions,
        workspace: u64,
    ) -> Result<()> {
        let (bundle, phases, live) = self.plan(
            placement.resource_bundle()?,
            device,
            load.retained_host_bytes,
            workspace,
            placement.transfer_staging_bytes(device)?,
        )?;
        let report = bundle.evaluate(&phases, &live, load.phase_memory, |domain| {
            placement.resource_capacity(domain)
        })?;
        let verdict = report.require();
        if let Some(progress) = &load.progress {
            progress.memory(bundle, report);
        }
        verdict
    }

    fn plan(
        self,
        loading: Bundle,
        device: &Device,
        retained: u64,
        workspace: u64,
        staging: u64,
    ) -> Result<(Bundle, Vec<Phase>, Vec<usize>)> {
        let mut live = Vec::new();
        let (mut bundle, staging_name) = if let Self::Synthesis {
            residency: Residency::Streaming(generator),
            ..
        } = self
        {
            let mut both = Bundle::default();
            both.append("generator/", generator)?;
            // Only the generator weights (including CPU weights), not host loading
            // scratch, are already allocated when admitting the codec.
            live.extend(
                both.all_backings()
                    .filter(|&id| matches!(both.backings[id].arena, Arena::Device { .. })),
            );
            both.append("codec/", &loading)?;
            (both, "request/transfer_staging")
        } else {
            (loading, "request/weight_staging")
        };
        let native = !matches!(device, Device::Cpu);
        // One execution owner retains one transfer cache. Awaited synthesis
        // uploads need at most one additional temporary slot.
        let staging = match self {
            Self::Synthesis { upload, .. } if native => add(&[staging, upload])?,
            _ => staging,
        };
        let arena = Arena::on(device)?;
        let host = bundle.backing("request/retained_host", Arena::Host { pinned: false }, retained);
        live.push(host);
        let staging = bundle.backing(staging_name, Arena::Host { pinned: true }, staging);
        let phases = match self {
            Self::Recognition {
                architecture,
                frontend,
                encoder,
                decoder,
            } => {
                let extra = bundle.backing("request/extra_workspace", arena, workspace);
                bundle.component("request/common", [host, staging, extra])?;
                let common = bundle.all_components();
                let mut phases = Vec::with_capacity(3);
                for (name, size) in [("frontend", frontend), ("encoder", encoder), ("decoder", decoder)] {
                    let backing = bundle.backing(format!("request/{name}"), arena, size);
                    let component = bundle.component(format!("request/{name}"), [backing])?;
                    phases.push(Phase::new(
                        format!("{architecture}_{name}"),
                        common.clone().chain([component]),
                    ));
                }
                phases
            }
            Self::Synthesis {
                residency,
                work,
                output,
                ..
            } => {
                let name = match residency {
                    Residency::Single(name) => name,
                    Residency::Streaming(_) => "tts_streaming",
                };
                let work = bundle.backing("request/known_working_tensors", arena, work);
                let extra = bundle.backing("request/extra_workspace", arena, workspace);
                bundle.component("request", [host, staging, work, extra])?;
                output_phases(&mut bundle, name, native, output)?
            }
        };
        Ok((bundle, phases, live))
    }
}

fn output_phases(bundle: &mut Bundle, name: &str, native: bool, waveform: u64) -> Result<Vec<Phase>> {
    let common = bundle.all_components();
    if waveform == 0 {
        return Ok(vec![Phase::new(name, common)]);
    }
    // On CPU the waveform tensor is already in known_working_tensors. Native
    // readback additionally owns a CPU destination and potentially temporary
    // pinned storage. That slot is released before the host samples are allocated.
    let destination = bundle.backing(
        "request/pcm_destination",
        Arena::Host { pinned: false },
        if native { waveform } else { 0 },
    );
    let temporary = bundle.backing(
        "request/pcm_transfer",
        Arena::Host { pinned: true },
        if native { waveform } else { 0 },
    );
    let samples = bundle.backing("request/pcm_samples", Arena::Host { pinned: false }, waveform);
    let readback = bundle.component("request/pcm_readback", [destination, temporary])?;
    let output = bundle.component("request/pcm_output", [destination, samples])?;
    Ok(vec![
        Phase::new(format!("{name}/readback"), common.clone().chain([readback])),
        Phase::new(format!("{name}/output"), common.chain([output])),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::resource::MemoryPolicy;

    #[test]
    fn recognition_reuses_workspace_between_phases() -> Result<()> {
        let mut loading = Bundle::default();
        let weight = loading.backing("weight/0", Arena::on(&Device::Cpu)?, 1000);
        loading.component("weights/model", [weight])?;
        let (bundle, phases, live) = SpeechWork::Recognition {
            architecture: "whisper",
            frontend: 32,
            encoder: 64,
            decoder: 16,
        }
        .plan(loading, &Device::Cpu, 50, 7, 11)?;
        // The weight, retained host data, extra workspace and staging span all three phases.
        let policy = MemoryPolicy {
            host_bytes: Some(1131),
            ..Default::default()
        };
        let report = bundle.evaluate(&phases, &live, policy, |_| Ok(None))?;
        assert!(!report.accepted);
        assert_eq!(report.phases[1].host_shortfall_bytes, Some(1));
        assert_eq!(report.phases[1].additional_host_bytes, 1082);
        assert_eq!(report.peak_pinned_bytes, 11);
        assert_eq!(
            report
                .phases
                .iter()
                .map(|p| (p.name.as_ref(), p.host_bytes))
                .collect::<Vec<_>>(),
            [
                ("whisper_frontend", 1100),
                ("whisper_encoder", 1132),
                ("whisper_decoder", 1084)
            ]
        );
        Ok(())
    }

    #[test]
    fn only_streaming_admits_the_codec_with_a_resident_generator() -> Result<()> {
        let mut generator = Bundle::default();
        let weight = generator.backing("weight/0", Arena::on(&Device::Cpu)?, 1000);
        generator.component("weights/model", [weight])?;
        let loading = generator.backing("loading/source", Arena::Host { pinned: false }, 17);
        generator.component("loading", [loading])?;
        let mut decoder = Bundle::default();
        let weight = decoder.backing("weight/0", Arena::on(&Device::Cpu)?, 2000);
        decoder.component("weights/model", [weight])?;
        let loading = decoder.backing("loading/source", Arena::Host { pinned: false }, 19);
        decoder.component("loading", [loading])?;
        let plan = |residency, retained| {
            SpeechWork::Synthesis {
                residency,
                work: 300,
                output: 100,
                upload: 0,
            }
            .plan(decoder.clone(), &Device::Cpu, retained, 7, 11)
        };
        let policy = MemoryPolicy {
            host_bytes: Some(3504),
            pinned_bytes: Some(11),
            ..Default::default()
        };
        let (bundle, phases, live) = plan(Residency::Single("tts_waveform"), 50)?;
        let report = bundle.evaluate(&phases, &live, policy, |_| Ok(None))?;
        assert_eq!(report.peak_host_bytes, 2487);
        assert_eq!(report.peaks[0].backing_bytes, 2307);
        assert_eq!(report.peaks[0].additional_bytes, 2307);

        let (bundle, phases, live) = plan(Residency::Streaming(&generator), 50)?;
        let report = bundle.evaluate(&phases, &live, policy, |_| Ok(None))?;
        assert!(report.accepted);
        // Generator+codec weights, both loading bounds, request work, caller
        // retention, shared transfer staging, extra workspace and one PCM buffer.
        assert_eq!(report.peak_host_bytes, 3504);
        assert_eq!(report.peak_pinned_bytes, 11);
        assert_eq!(report.phases[1].additional_host_bytes, 2454);
        // The already loaded generator is retained in the total, but is not
        // charged as a second allocation against current device availability.
        assert_eq!(report.peaks[0].backing_bytes, 3307);
        assert_eq!(report.peaks[0].additional_bytes, 2307);
        for policy in [
            MemoryPolicy {
                host_bytes: Some(3503),
                ..policy
            },
            MemoryPolicy {
                pinned_bytes: Some(10),
                ..policy
            },
        ] {
            assert!(!bundle.evaluate(&phases, &live, policy, |_| Ok(None))?.accepted);
        }
        let (bundle, phases, live) = plan(Residency::Streaming(&generator), 51)?;
        assert!(!bundle.evaluate(&phases, &live, policy, |_| Ok(None))?.accepted);
        Ok(())
    }

    #[test]
    fn waveform_readback_and_publish_have_distinct_peaks() -> Result<()> {
        let waveform = 300 * 1920 * 4;
        let mut bundle = Bundle::default();
        let phases = output_phases(&mut bundle, "tts", true, waveform)?;
        let policy = MemoryPolicy {
            host_bytes: Some(2 * waveform),
            pinned_bytes: Some(waveform),
            ..Default::default()
        };
        let report = bundle.evaluate(&phases, &[], policy, |_| Ok(None))?;
        assert!(report.accepted);
        assert_eq!(report.peak_host_bytes, 4_608_000);
        assert_eq!(report.peak_pinned_bytes, 2_304_000);
        for policy in [
            MemoryPolicy {
                host_bytes: Some(2 * waveform - 1),
                ..policy
            },
            MemoryPolicy {
                pinned_bytes: Some(waveform - 1),
                ..policy
            },
        ] {
            assert!(!bundle.evaluate(&phases, &[], policy, |_| Ok(None))?.accepted);
        }
        let mut cpu = Bundle::default();
        let pcm = cpu.backing("waveform", Arena::on(&Device::Cpu)?, waveform);
        cpu.component("decoder", [pcm])?;
        let phases = output_phases(&mut cpu, "tts", false, waveform)?;
        let report = cpu.evaluate(&phases, &[], policy, |_| Ok(None))?;
        assert_eq!(report.peak_host_bytes, 2 * waveform);
        assert_eq!(report.peak_pinned_bytes, 0);
        Ok(())
    }
}
