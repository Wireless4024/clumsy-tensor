//! Bounded WebM/Opus ingestion. Container timing follows Matroska's A_OPUS
//! mapping; decoded audio uses the 48 kHz Opus clock, not OpusHead's input hint.
use super::{
    DecodedAudio,
    MAX_AUDIO_BYTES,
    MAX_SECONDS,
    resample,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use opus::{
    Channels,
    Decoder,
};
use webm_iterable::{
    WebmIterator,
    matroska_spec::{
        EbmlTag,
        Master,
        MatroskaSpec as Tag,
    },
};

const RATE: usize = 48_000;
const MAX_PACKET_SAMPLES: usize = RATE * 120 / 1000;
const MAX_OPUS_SAMPLES: usize = RATE * MAX_SECONDS;

#[derive(Default)]
struct Track {
    number: Option<u64>,
    kind: Option<u64>,
    codec: Option<String>,
    private: Option<Vec<u8>>,
    channels: Option<u64>,
    rate: Option<f64>,
    delay: Option<u64>,
}

fn once<T>(slot: &mut Option<T>, value: T) -> Result<()> {
    ensure!(slot.is_none(), "WebM contains a duplicate audio field");
    *slot = Some(value);
    Ok(())
}

fn ns_samples(ns: u64) -> Result<usize> {
    usize::try_from((u128::from(ns) * RATE as u128 + 500_000_000) / 1_000_000_000)
        .context("WebM padding sample count overflow")
}

struct Audio {
    decoder: Decoder,
    track: u64,
    channels: usize,
    skip: usize,
    decoded: usize,
    decode_limit: usize,
    pcm: Vec<f32>,
    frame: Vec<i16>,
}

impl Audio {
    fn new(track: Track) -> Result<Self> {
        ensure!(
            track.kind == Some(2) && track.codec.as_deref() == Some("A_OPUS"),
            "WebM requires one Opus audio track"
        );
        let number = track.number.context("WebM audio track lacks a number")?;
        ensure!(number > 0, "WebM track number must be positive");
        let header = track.private.context("WebM Opus track lacks OpusHead")?;
        ensure!(
            header.len() >= 19 && &header[..8] == b"OpusHead" && (1..=15).contains(&header[8]) && header[18] == 0,
            "WebM requires a valid mono/stereo OpusHead with channel mapping family zero"
        );
        let channels = usize::from(header[9]);
        ensure!(
            matches!(channels, 1 | 2) && track.channels.unwrap_or(1) == channels as u64,
            "WebM Opus channels must consistently describe mono or stereo"
        );
        ensure!(
            track.rate.is_none_or(|rate| rate.is_finite() && rate > 0.),
            "WebM sampling frequency must be finite and positive"
        );
        let skip = usize::from(u16::from_le_bytes([header[10], header[11]]));
        if let Some(delay) = track.delay {
            ensure!(
                ns_samples(delay)? == skip,
                "WebM codec delay disagrees with Opus pre-skip"
            );
        }
        let mut decoder = Decoder::new(
            RATE as u32,
            if channels == 1 {
                Channels::Mono
            } else {
                Channels::Stereo
            },
        )?;
        decoder.set_gain(i32::from(i16::from_le_bytes([header[16], header[17]])))?;
        Ok(Self {
            decoder,
            track: number,
            channels,
            skip,
            decoded: 0,
            // Priming and one final padded packet may extend the encoded stream
            // beyond 30 seconds; discarded packets cannot authorize unbounded work.
            decode_limit: MAX_OPUS_SAMPLES + skip + MAX_PACKET_SAMPLES,
            pcm: Vec::new(),
            frame: vec![0; MAX_PACKET_SAMPLES * channels],
        })
    }

    fn block(&mut self, block: &[u8], padding: i64) -> Result<()> {
        let (track, width) = vint(block)?;
        ensure!(track == self.track, "WebM contains a block for another track");
        ensure!(
            block.len() > width + 3,
            "WebM contains an empty or truncated audio block"
        );
        // Chromium writes one Opus packet per block. Reject lacing before
        // touching packet bytes; no unchecked third-party lacing helper is used.
        ensure!(
            block[width + 2] & 0x06 == 0,
            "WebM laced audio blocks are not supported"
        );
        let packet = &block[width + 3..];
        let count = self
            .decoder
            .decode(packet, &mut self.frame, false)
            .context("decode WebM Opus packet")?;
        ensure!(
            count > 0 && count <= MAX_PACKET_SAMPLES,
            "invalid decoded Opus frame size"
        );
        self.decoded = self.decoded.checked_add(count).context("Opus sample count overflow")?;
        ensure!(
            self.decoded <= self.decode_limit,
            "WebM decoded duration exceeds the {MAX_SECONDS}-second ingress bound"
        );
        let trim = ns_samples(padding.unsigned_abs())?;
        ensure!(trim <= count, "WebM discard padding exceeds its block");
        let priming = self.skip.min(count);
        self.skip -= priming;
        let start = priming.max(if padding < 0 { trim } else { 0 });
        let end = count - if padding > 0 { trim } else { 0 };
        ensure!(start <= end, "WebM priming and discard padding overlap");
        ensure!(
            self.pcm.len() + end - start <= MAX_OPUS_SAMPLES,
            "WebM duration exceeds {MAX_SECONDS} seconds"
        );
        self.pcm.extend(
            self.frame[start * self.channels..end * self.channels]
                .chunks_exact(self.channels)
                .map(|frame| {
                    frame.iter().map(|&value| f32::from(value)).sum::<f32>() / (32768. * self.channels as f32)
                }),
        );
        Ok(())
    }

    fn finish(self) -> Result<DecodedAudio> {
        ensure!(
            self.skip == 0 && !self.pcm.is_empty(),
            "WebM contains no audio after codec trimming"
        );
        let duration_seconds = self.pcm.len() as f64 / RATE as f64;
        Ok(DecodedAudio {
            samples: resample::to_16khz(self.pcm, RATE as u32),
            duration_seconds,
        })
    }
}

/// Read the data value of an EBML variable-length integer with checked bounds.
fn vint(bytes: &[u8]) -> Result<(u64, usize)> {
    let first = *bytes.first().context("truncated WebM integer")?;
    let width = first.leading_zeros() as usize + 1;
    ensure!(width <= 8 && bytes.len() >= width, "invalid or truncated WebM integer");
    let mut value = u64::from(first & (0xffu16 >> width) as u8);
    for &byte in &bytes[1..width] {
        value = (value << 8) | u64::from(byte);
    }
    Ok((value, width))
}

/// The iterator closes open masters at EOF. Independently check known extents
/// against the uploaded bytes so that a cut-off master cannot look complete.
fn master_extent(bytes: &[u8], offset: usize, tag: &Tag) -> Result<()> {
    let data = bytes.get(offset..).context("invalid WebM element offset")?;
    let (_, id_width) = vint(data)?;
    ensure!(id_width <= 4, "invalid WebM element ID");
    let (size, size_width) = vint(&data[id_width..])?;
    if size == (1u64 << (size_width * 7)) - 1 {
        ensure!(
            matches!(tag, Tag::Segment(_) | Tag::Cluster(_)),
            "unknown WebM extent is supported only for Segment and Cluster"
        );
    } else {
        let size = usize::try_from(size).context("WebM element size overflow")?;
        ensure!(
            size <= data.len().saturating_sub(id_width + size_width),
            "truncated WebM master element"
        );
    }
    Ok(())
}

pub(super) fn decode(bytes: &[u8]) -> Result<DecodedAudio> {
    ensure!(bytes.len() <= MAX_AUDIO_BYTES, "audio exceeds the bounded upload size");
    ensure!(
        bytes.starts_with(b"\x1a\x45\xdf\xa3"),
        "audio must contain RIFF/WAVE or WebM/Opus"
    );
    let mut tags = WebmIterator::new(bytes, &[]);
    tags.set_max_allowable_tag_size(Some(bytes.len()));
    let mut track = None::<Track>;
    let mut audio = None::<Audio>;
    let mut group = None::<(Option<Vec<u8>>, Option<i64>)>;
    let mut doc_type = None;
    let mut segments = 0;
    let mut count = 0;
    while let Some(tag) = tags.next() {
        // Some parser errors retain raw field bytes and print every byte in
        // Display. Drop that payload instead of expanding it into an HTTP error.
        let tag =
            tag.map_err(|_| anyhow::anyhow!("invalid WebM container near byte {}", tags.last_emitted_tag_offset()))?;
        count += 1;
        ensure!(count <= 65_536, "WebM contains too many container elements");
        if matches!(tag.as_master(), Some(Master::Start | Master::Full(_))) {
            master_extent(bytes, tags.last_emitted_tag_offset(), &tag)?;
        }
        match tag {
            Tag::DocType(value) => {
                ensure!(value == "webm", "only the WebM container is supported");
                once(&mut doc_type, value)?;
            }
            Tag::Segment(Master::Start) => {
                segments += 1;
                ensure!(
                    segments == 1 && doc_type.is_some(),
                    "WebM requires one segment after its header"
                );
            }
            Tag::TrackEntry(Master::Start) => {
                ensure!(
                    track.is_none() && audio.is_none(),
                    "WebM requires exactly one audio track"
                );
                track = Some(Track::default());
            }
            Tag::TrackEntry(Master::End) => {
                audio = Some(Audio::new(track.take().context("unexpected WebM track end")?)?);
            }
            Tag::TrackNumber(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.number,
                value,
            )?,
            Tag::TrackType(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.kind,
                value,
            )?,
            Tag::CodecID(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.codec,
                value,
            )?,
            Tag::CodecPrivate(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.private,
                value,
            )?,
            Tag::Channels(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.channels,
                value,
            )?,
            Tag::SamplingFrequency(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.rate,
                value,
            )?,
            Tag::OutputSamplingFrequency(value) => {
                ensure!(value == RATE as f64, "WebM Opus output frequency must be 48000 Hz")
            }
            Tag::CodecDelay(value) => once(
                &mut track.as_mut().context("WebM track field outside a track")?.delay,
                value,
            )?,
            Tag::ContentEncodings(_) => bail!("WebM encoded or encrypted tracks are not supported"),
            Tag::CodecState(_) => bail!("WebM codec state changes are not supported"),
            Tag::EncryptedBlock(_) => bail!("WebM encrypted audio blocks are not supported"),
            Tag::BlockGroup(Master::Start) => {
                ensure!(group.is_none(), "nested WebM block groups are not supported");
                group = Some((None, None));
            }
            Tag::Block(value) => once(&mut group.as_mut().context("WebM block outside a group")?.0, value)?,
            Tag::DiscardPadding(value) => once(&mut group.as_mut().context("WebM padding outside a group")?.1, value)?,
            Tag::BlockGroup(Master::End) => {
                let (block, padding) = group.take().context("unexpected WebM block group end")?;
                audio
                    .as_mut()
                    .context("WebM audio precedes its track")?
                    .block(&block.context("WebM block group lacks audio")?, padding.unwrap_or(0))?;
            }
            Tag::SimpleBlock(value) => audio
                .as_mut()
                .context("WebM audio precedes its track")?
                .block(&value, 0)?,
            _ => {}
        }
    }
    ensure!(
        segments == 1 && track.is_none() && group.is_none(),
        "incomplete WebM container"
    );
    audio.context("WebM contains no Opus audio track")?.finish()
}

#[cfg(test)]
mod tests;
