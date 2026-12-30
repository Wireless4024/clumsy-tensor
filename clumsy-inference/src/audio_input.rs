//! Bounded waveform ingress shared by speech recognition backends.
#[cfg(any(feature = "audio-io", test))]
mod resample;
#[cfg(feature = "audio-io")]
mod webm;

#[cfg(any(feature = "audio-io", test))]
pub(crate) use clumsy_transformer::{
    AUDIO_SAMPLE_RATE as SAMPLE_RATE,
    MAX_AUDIO_SAMPLES as MAX_SAMPLES,
};
#[cfg(any(feature = "audio-io", test))]
pub(crate) const MAX_SECONDS: usize = MAX_SAMPLES / SAMPLE_RATE;
#[cfg(any(feature = "audio-io", test))]
pub(crate) const MAX_INPUT_RATE: u32 = 48_000;
#[cfg(any(feature = "audio-io", test))]
pub(crate) const MAX_AUDIO_BYTES: usize = MAX_INPUT_RATE as usize * MAX_SECONDS * 4 + 65_536;

#[cfg(any(feature = "audio-io", test))]
pub(crate) struct DecodedAudio {
    pub samples: Vec<f32>,
    pub duration_seconds: f64,
}

/// Inspect the encoded bytes; filenames and MIME declarations do not select a decoder.
#[cfg(feature = "audio-io")]
pub(crate) fn decode_audio(bytes: &[u8]) -> anyhow::Result<DecodedAudio> {
    if bytes.starts_with(b"RIFF") {
        decode_wav(bytes)
    } else {
        webm::decode(bytes)
    }
}

pub(crate) fn is_wave(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE")
}

/// Decode mono RIFF/WAVE and normalize 8–48 kHz input to 16 kHz.
/// Unknown chunks are skipped within the same bounded RIFF extent. Duplicate
/// format/data chunks, inconsistent rates/extents and unsupported codecs fail.
#[cfg(any(feature = "audio-io", test))]
pub(crate) fn decode_wav(bytes: &[u8]) -> anyhow::Result<DecodedAudio> {
    use anyhow::{
        Context,
        ensure,
    };
    ensure!(bytes.len() <= MAX_AUDIO_BYTES, "WAV exceeds the bounded upload size");
    ensure!(is_wave(bytes), "audio must be a little-endian RIFF/WAVE file");
    let u16_at = |data: &[u8], offset| u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap());
    let u32_at = |data: &[u8], offset| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
    ensure!(
        (u32_at(bytes, 4) as usize).checked_add(8) == Some(bytes.len()),
        "WAV RIFF length does not match the file"
    );
    let (mut format, mut audio) = (None, None);
    let mut cursor = 12usize;
    while cursor < bytes.len() {
        ensure!(bytes.len() - cursor >= 8, "truncated WAV chunk header");
        let name = &bytes[cursor..cursor + 4];
        let length = u32_at(bytes, cursor + 4) as usize;
        let start = cursor + 8;
        let end = start.checked_add(length).context("WAV chunk extent overflow")?;
        let padded = end.checked_add(length % 2).context("WAV padding extent overflow")?;
        ensure!(padded <= bytes.len(), "WAV chunk extends beyond the file");
        match name {
            b"fmt " => {
                ensure!(format.is_none(), "WAV contains duplicate format chunks");
                ensure!(
                    length == 16 || (length == 18 && u16_at(bytes, start + 16) == 0),
                    "WAV requires a basic PCM16 or IEEE F32 format chunk"
                );
                format = Some(&bytes[start..end]);
            }
            b"data" => {
                ensure!(audio.is_none(), "WAV contains duplicate data chunks");
                audio = Some(&bytes[start..end]);
            }
            _ => {}
        }
        cursor = padded;
    }
    let format = format.context("WAV lacks a format chunk")?;
    let audio = audio.context("WAV lacks an audio data chunk")?;
    let encoding = u16_at(format, 0);
    let channels = u16_at(format, 2);
    let rate = u32_at(format, 4);
    let byte_rate = u32_at(format, 8);
    let alignment = u16_at(format, 12) as usize;
    let bits = u16_at(format, 14);
    ensure!(
        channels == 1 && (8_000..=MAX_INPUT_RATE).contains(&rate),
        "WAV must be mono at a sample rate in 8000..=48000 Hz"
    );
    ensure!(
        matches!((encoding, bits), (1, 16) | (3, 32)),
        "WAV supports PCM16 or IEEE F32 samples only"
    );
    let sample_bytes = usize::from(bits / 8);
    ensure!(
        alignment == sample_bytes && byte_rate == rate * sample_bytes as u32,
        "WAV block alignment or byte rate is inconsistent"
    );
    ensure!(
        !audio.is_empty() && audio.len().is_multiple_of(sample_bytes),
        "WAV audio data is empty or has a partial sample"
    );
    let count = audio.len() / sample_bytes;
    ensure!(
        count <= rate as usize * MAX_SECONDS,
        "WAV duration exceeds {MAX_SECONDS} seconds"
    );
    let samples = if encoding == 1 {
        audio
            .as_chunks::<2>()
            .0
            .iter()
            .map(|sample| i16::from_le_bytes(*sample) as f32 / 32768.)
            .collect::<Vec<_>>()
    } else {
        audio
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_le_bytes(*sample))
            .collect::<Vec<_>>()
    };
    ensure!(
        samples
            .iter()
            .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample)),
        "WAV floating samples must be finite and within [-1,1]"
    );
    Ok(DecodedAudio {
        samples: resample::to_16khz(samples, rate),
        duration_seconds: count as f64 / f64::from(rate),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(encoding: u16, bits: u16, channels: u16, rate: u32, samples: &[u8]) -> Vec<u8> {
        let alignment = channels * (bits / 8);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + samples.len() as u32 + samples.len() as u32 % 2).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&encoding.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * u32::from(alignment)).to_le_bytes());
        bytes.extend_from_slice(&alignment.to_le_bytes());
        bytes.extend_from_slice(&bits.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        bytes.extend_from_slice(samples);
        if !samples.len().is_multiple_of(2) {
            bytes.push(0);
        }
        bytes
    }
    #[test]
    fn wav_preserves_pcm_endpoints_and_f32_values() -> anyhow::Result<()> {
        let pcm: Vec<_> = [-32768i16, -16384, 0, 16384, 32767]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        assert_eq!(
            decode_wav(&wav(1, 16, 1, 16_000, &pcm))?.samples,
            [-1., -0.5, 0., 0.5, 32767. / 32768.]
        );
        let expected = [-1f32, -0.125, -0., 0., f32::from_bits(1), 0.25, 1.];
        let float: Vec<_> = expected.into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(
            decode_wav(&wav(3, 32, 1, 16_000, &float))?
                .samples
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
        Ok(())
    }
    #[test]
    fn wav_rejects_unsupported_or_ambiguous_input() {
        for input in [
            wav(1, 16, 2, 16_000, &[0; 4]),
            wav(1, 16, 1, 7_999, &[0; 2]),
            wav(1, 16, 1, 48_001, &[0; 2]),
            wav(1, 24, 1, 16_000, &[0; 3]),
            wav(3, 32, 1, 16_000, &f32::NAN.to_le_bytes()),
            wav(3, 32, 1, 16_000, &1.01f32.to_le_bytes()),
            wav(3, 32, 1, 24_000, &f32::NAN.to_le_bytes()),
            wav(3, 32, 1, 48_000, &f32::INFINITY.to_le_bytes()),
            wav(3, 32, 1, 24_000, &1.01f32.to_le_bytes()),
            wav(1, 16, 1, 16_000, &[]),
            wav(1, 16, 1, 16_000, &[0]),
            wav(1, 16, 1, 16_000, &vec![0; (MAX_SAMPLES + 1) * 2]),
        ] {
            assert!(decode_wav(&input).is_err());
        }
        let valid = wav(1, 16, 1, 16_000, &[0; 2]);
        for length in 0..valid.len() {
            assert!(decode_wav(&valid[..length]).is_err(), "truncation at {length}");
        }
        let mut duplicate = valid.clone();
        duplicate.extend_from_slice(&valid[36..]);
        let length = (duplicate.len() - 8) as u32;
        duplicate[4..8].copy_from_slice(&length.to_le_bytes());
        assert!(decode_wav(&duplicate).is_err());
        let mut bad_rate = valid;
        bad_rate[28..32].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_wav(&bad_rate).is_err());
    }
    #[test]
    fn wav_accepts_unknown_padded_chunks_and_exact_duration_limit() -> anyhow::Result<()> {
        let mut input = wav(1, 16, 1, 16_000, &vec![0; MAX_SAMPLES * 2]);
        input.extend_from_slice(b"JUNK\x01\0\0\0x\0");
        let length = (input.len() - 8) as u32;
        input[4..8].copy_from_slice(&length.to_le_bytes());
        assert_eq!(decode_wav(&input)?.samples.len(), MAX_SAMPLES);
        Ok(())
    }

    #[test]
    fn wav_source_rate_duration_and_normalized_count() -> anyhow::Result<()> {
        for rate in [8_000u32, 48_000] {
            let count = rate as usize * 30;
            let audio = decode_wav(&wav(3, 32, 1, rate, &vec![0; count * 4]))?;
            assert_eq!(audio.samples.len(), MAX_SAMPLES);
            assert_eq!(audio.duration_seconds, 30.);
            assert!(decode_wav(&wav(1, 16, 1, rate, &vec![0; (count + 1) * 2])).is_err());
        }
        for (rate, count, expected) in [
            (24_000, 24_001, 16_001),
            (16_001, 16_000, 16_000),
            (47_999, 48_002, 16_002),
        ] {
            let audio = decode_wav(&wav(1, 16, 1, rate, &vec![0; count * 2]))?;
            assert_eq!(audio.samples.len(), expected);
            assert_eq!(audio.duration_seconds, count as f64 / f64::from(rate));
            assert!(audio.samples.iter().all(|x| *x == 0.));
        }
        Ok(())
    }

    #[test]
    #[ignore = "set CLUMSY_RESAMPLE_SOURCE_WAV and CLUMSY_RESAMPLE_REFERENCE_WAV from the TorchAudio fixture generator"]
    fn external_wav_actual_speech_resampling_reference() -> anyhow::Result<()> {
        let source = std::fs::read(std::env::var("CLUMSY_RESAMPLE_SOURCE_WAV")?)?;
        let actual = decode_wav(&source)?;
        let expected = decode_wav(&std::fs::read(std::env::var("CLUMSY_RESAMPLE_REFERENCE_WAV")?)?)?;
        assert_eq!(actual.samples.len(), expected.samples.len());
        // The generator writes a canonical 44-byte WAV header. Check source
        // duration independently; ceiling can extend the normalized reference.
        assert_eq!(&source[36..40], b"data");
        let source_bytes = u32::from_le_bytes(source[40..44].try_into().unwrap());
        let source_byte_rate = u32::from_le_bytes(source[28..32].try_into().unwrap());
        assert_eq!(source.len(), source_bytes as usize + 44);
        assert_eq!(
            actual.duration_seconds,
            f64::from(source_bytes) / f64::from(source_byte_rate)
        );
        let max_error = actual
            .samples
            .iter()
            .zip(&expected.samples)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "resampled speech: {} samples, source duration {}, reference duration {}, max absolute error {max_error}",
            actual.samples.len(),
            actual.duration_seconds,
            expected.duration_seconds
        );
        assert!(max_error <= 1e-7);
        Ok(())
    }
}
