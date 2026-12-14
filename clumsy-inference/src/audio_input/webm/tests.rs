use super::*;
use opus::{
    Application,
    Encoder,
};
use webm_iterable::WebmWriter;

fn encoded_packet(channels: u8) -> Result<Vec<u8>> {
    let mut encoder = Encoder::new(
        RATE as u32,
        if channels == 1 {
            Channels::Mono
        } else {
            Channels::Stereo
        },
        Application::Audio,
    )?;
    let mut packet = vec![0; 4000];
    let length = encoder.encode(&vec![0; 960 * usize::from(channels)], &mut packet)?;
    packet.truncate(length);
    Ok(packet)
}

fn track(channels: u8, skip: u16) -> Tag {
    let mut header = b"OpusHead".to_vec();
    header.extend([1, channels]);
    header.extend(skip.to_le_bytes());
    header.extend((RATE as u32).to_le_bytes());
    header.extend([0, 0, 0]);
    Tag::TrackEntry(Master::Full(vec![
        Tag::TrackNumber(1),
        Tag::TrackUID(1),
        Tag::TrackType(2),
        Tag::CodecID("A_OPUS".into()),
        Tag::CodecPrivate(header),
        Tag::CodecDelay(u64::from(skip) * 1_000_000_000 / RATE as u64),
        Tag::Audio(Master::Full(vec![
            Tag::Channels(u64::from(channels)),
            Tag::SamplingFrequency(RATE as f64),
        ])),
    ]))
}

fn container(tracks: Vec<Tag>, blocks: Vec<Tag>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut writer = WebmWriter::new(&mut bytes);
    writer.write(&Tag::Ebml(Master::Full(vec![
        Tag::EbmlVersion(1),
        Tag::EbmlReadVersion(1),
        Tag::EbmlMaxIdLength(4),
        Tag::EbmlMaxSizeLength(8),
        Tag::DocType("webm".into()),
        Tag::DocTypeVersion(4),
        Tag::DocTypeReadVersion(2),
    ])))?;
    writer.write(&Tag::Segment(Master::Full(vec![
        Tag::Info(Master::Full(vec![Tag::TimestampScale(1_000_000)])),
        Tag::Tracks(Master::Full(tracks)),
        Tag::Cluster(Master::Full(std::iter::once(Tag::Timestamp(0)).chain(blocks).collect())),
    ])))?;
    drop(writer);
    Ok(bytes)
}

fn block(packet: &[u8]) -> Vec<u8> {
    let mut block = vec![0x81, 0, 0, 0];
    block.extend_from_slice(packet);
    block
}

fn recording(channels: u8, packets: usize, skip: u16, padding: i64) -> Result<Vec<u8>> {
    let packet = block(&encoded_packet(channels)?);
    let mut blocks = vec![Tag::SimpleBlock(packet.clone()); packets - 1];
    blocks.push(Tag::BlockGroup(Master::Full(vec![
        Tag::Block(packet),
        Tag::DiscardPadding(padding),
    ])));
    container(vec![track(channels, skip)], blocks)
}

#[test]
fn mono_stereo_and_codec_trimming_have_exact_sample_counts() -> Result<()> {
    for channels in [1, 2] {
        let audio = decode(&recording(channels, 2, 312, 13_500_000)?)?;
        assert_eq!(audio.samples.len(), 320);
        assert_eq!(audio.duration_seconds, 0.02);
        assert!(
            audio
                .samples
                .iter()
                .all(|sample| sample.is_finite() && (-1. ..=1.).contains(sample))
        );
    }
    // An eight-byte unknown Segment size is what streaming browser writers use.
    assert_eq!(vint(&[1, 255, 255, 255, 255, 255, 255, 255])?, ((1 << 56) - 1, 8));
    Ok(())
}

#[test]
fn thirty_seconds_is_accepted_and_one_extra_sample_is_rejected() -> Result<()> {
    let exact = recording(1, 1501, 312, 13_500_000)?;
    let audio = decode(&exact)?;
    assert_eq!(audio.samples.len(), super::super::MAX_SAMPLES);
    assert_eq!(audio.duration_seconds, 30.);
    let one_extra_sample = recording(1, 1501, 312, 13_479_167)?;
    assert!(
        decode(&one_extra_sample)
            .err()
            .unwrap()
            .to_string()
            .contains("30 seconds")
    );
    assert!(decode(&recording(1, 1600, 0, 0)?).is_err());
    Ok(())
}

#[test]
fn malformed_and_unsupported_media_fail_without_panicking() -> Result<()> {
    let packet = block(&encoded_packet(1)?);
    let valid = container(vec![track(1, 0)], vec![Tag::SimpleBlock(packet.clone())])?;
    for end in 0..valid.len() {
        assert!(decode(&valid[..end]).is_err(), "accepted truncated byte extent {end}");
    }
    assert!(decode(&vec![0; MAX_AUDIO_BYTES + 1]).is_err());
    assert!(decode(&container(vec![track(1, 0), track(1, 0)], vec![])?).is_err());
    for bad in [
        vec![],
        vec![0x81, 0, 0, 0],
        vec![0x81, 0, 0, 0x06, 0xff],
        vec![0x82, 0, 0, 0, 0xff],
        vec![0x81, 0, 0, 0, 0xff],
    ] {
        assert!(decode(&container(vec![track(1, 0)], vec![Tag::SimpleBlock(bad)])?).is_err());
    }
    let Tag::TrackEntry(Master::Full(mut fields)) = track(1, 0) else {
        unreachable!()
    };
    fields.push(Tag::ContentEncodings(Master::Full(vec![])));
    assert!(
        decode(&container(
            vec![Tag::TrackEntry(Master::Full(fields))],
            vec![Tag::SimpleBlock(packet)]
        )?)
        .is_err()
    );
    let mut bad_codec = valid;
    let pos = bad_codec.windows(6).position(|window| window == b"A_OPUS").unwrap();
    bad_codec[pos..pos + 6].copy_from_slice(b"A_FLAC");
    assert!(decode(&bad_codec).is_err());
    Ok(())
}

#[test]
fn contradictory_header_delay_and_excess_padding_fail() -> Result<()> {
    let Tag::TrackEntry(Master::Full(mut fields)) = track(1, 312) else {
        unreachable!()
    };
    let delay = fields
        .iter_mut()
        .find(|field| matches!(field, Tag::CodecDelay(_)))
        .unwrap();
    *delay = Tag::CodecDelay(0);
    let packet = block(&encoded_packet(1)?);
    assert!(
        decode(&container(
            vec![Tag::TrackEntry(Master::Full(fields))],
            vec![Tag::SimpleBlock(packet)]
        )?)
        .is_err()
    );
    assert!(decode(&recording(1, 1, 0, 1_000_000_000)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a captured WebM and an independently decoded mono WAV"]
fn external_webm_matches_reference_duration_and_reports_decode_difference() -> Result<()> {
    let audio = decode(&std::fs::read(std::env::var("CLUMSY_WEBM_INPUT")?)?)?;
    let reference = super::super::decode_wav(&std::fs::read(std::env::var("CLUMSY_WEBM_REFERENCE_WAV")?)?)?;
    assert_eq!(audio.samples.len(), reference.samples.len());
    assert_eq!(audio.duration_seconds, reference.duration_seconds);
    let max = audio
        .samples
        .iter()
        .zip(&reference.samples)
        .map(|(a, b)| f32::abs(a - b))
        .fold(0., f32::max);
    let rms = (audio
        .samples
        .iter()
        .zip(&reference.samples)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / audio.samples.len() as f64)
        .sqrt();
    println!(
        "WEBM_REFERENCE samples={} duration={} max_difference={} rms_difference={}",
        audio.samples.len(),
        audio.duration_seconds,
        max,
        rms
    );
    Ok(())
}

#[test]
fn input_rate_hints_do_not_change_the_opus_decoding_clock() -> Result<()> {
    let packet = block(&encoded_packet(1)?);
    let original = decode(&container(vec![track(1, 0)], vec![Tag::SimpleBlock(packet.clone())])?)?;
    for hint in [8000u32, 16000, 24000, 44100] {
        let Tag::TrackEntry(Master::Full(mut fields)) = track(1, 0) else {
            unreachable!()
        };
        for field in &mut fields {
            match field {
                Tag::CodecPrivate(header) => header[12..16].copy_from_slice(&hint.to_le_bytes()),
                Tag::Audio(Master::Full(audio)) => {
                    for value in audio {
                        if let Tag::SamplingFrequency(rate) = value {
                            *rate = f64::from(hint);
                        }
                    }
                }
                _ => {}
            }
        }
        let audio = decode(&container(
            vec![Tag::TrackEntry(Master::Full(fields))],
            vec![Tag::SimpleBlock(packet.clone())],
        )?)?;
        assert_eq!(audio.samples, original.samples);
        assert_eq!(audio.duration_seconds, original.duration_seconds);
    }
    Ok(())
}

#[test]
fn unsupported_state_changes_and_encrypted_audio_cannot_be_silently_skipped() -> Result<()> {
    let packet = block(&encoded_packet(1)?);
    let state_change = Tag::BlockGroup(Master::Full(vec![
        Tag::Block(packet.clone()),
        Tag::CodecState(b"OpusHead".to_vec()),
    ]));
    for unsupported in [state_change, Tag::EncryptedBlock(vec![1, 2, 3])] {
        let bytes = container(vec![track(1, 0)], vec![Tag::SimpleBlock(packet.clone()), unsupported])?;
        assert!(decode(&bytes).is_err());
    }
    Ok(())
}

#[test]
fn invalid_utf8_metadata_does_not_expand_into_a_payload_sized_error() -> Result<()> {
    let mut bytes = container(vec![track(1, 0)], vec![Tag::SimpleBlock(block(&encoded_packet(1)?))])?;
    let offset = bytes.windows(4).position(|window| window == b"webm").unwrap();
    bytes[offset..offset + 4].fill(255);
    let error = format!("{:#}", decode(&bytes).err().unwrap());
    assert!(error.contains("invalid WebM container near byte"));
    assert!(error.len() < 128, "{error}");
    // A large, correctly bounded EBML header with invalid UTF-8 DocType data.
    let mut large = vec![0x1a, 0x45, 0xdf, 0xa3, 0x20, 0x40, 0x05, 0x42, 0x82, 0x20, 0x40, 0x00];
    large.extend(std::iter::repeat_n(255, 16_384));
    let error = format!("{:#}", decode(&large).err().unwrap());
    assert!(error.contains("invalid WebM container near byte"));
    assert!(error.len() < 128, "{error}");
    Ok(())
}
