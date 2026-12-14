//! Optional host-side decoding at the RGB8 boundary, independent of tensor backends.
use super::{
    RgbImage,
    product,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use image::{
    ColorType,
    DynamicImage,
    ImageDecoder,
    ImageFormat,
    ImageReader,
    Limits,
    metadata::Orientation,
};
use std::{
    fs::File,
    io::{
        Cursor,
        Read,
    },
    path::Path,
};

/// Admission limits for encoded input and individual decoded pixel buffers.
///
/// These are not peak-memory reservations: encoded bytes, decoder scratch,
/// orientation/RGB conversion copies and allocator overhead can coexist. The
/// decoder also receives `max_decoded_bytes` as its best-effort allocation limit.
#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    pub max_encoded_bytes: usize,
    pub max_decoded_bytes: usize,
    pub max_dimension: u32,
}
impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_encoded_bytes: 32 * 1024 * 1024,
            max_decoded_bytes: 128 * 1024 * 1024,
            max_dimension: 32768,
        }
    }
}
impl DecodeOptions {
    fn validate(self) -> Result<()> {
        ensure!(
            self.max_encoded_bytes > 0 && self.max_encoded_bytes < isize::MAX as usize,
            "invalid encoded-image byte limit"
        );
        ensure!(
            self.max_decoded_bytes > 0 && self.max_decoded_bytes <= isize::MAX as usize,
            "invalid decoded-image byte limit"
        );
        ensure!(self.max_dimension > 0, "image dimension limit must be positive");
        Ok(())
    }
}

// image-webp 0.2.4 can record unchecked metadata ranges, including mistaken
// ANMF payload headers. Never request its allocating orientation/EXIF path.
// Read orientation from a checked, borrowed top-level EXIF payload instead,
// and keep pixel decoding inside the declared RIFF extent.
fn webp_input(bytes: &[u8]) -> Result<(&[u8], Orientation)> {
    ensure!(bytes.len() >= 12, "truncated WebP RIFF header");
    let size = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let end = size.checked_add(8).context("WebP RIFF extent overflow")?;
    ensure!(end >= 12 && end <= bytes.len(), "invalid WebP RIFF extent");
    let mut offset = 12usize;
    let mut exif = None;
    while offset < end {
        let payload = offset.checked_add(8).context("WebP chunk header overflow")?;
        ensure!(payload <= end, "truncated WebP chunk header");
        let kind = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..payload].try_into()?) as usize;
        let payload_end = payload.checked_add(size).context("WebP chunk extent overflow")?;
        offset = payload_end
            .checked_add(size & 1)
            .context("WebP chunk padding overflow")?;
        ensure!(offset <= end, "WebP chunk exceeds RIFF extent");
        if exif.is_none() && kind == b"EXIF" {
            exif = Some(&bytes[payload..payload_end]);
        }
    }
    let orientation = exif
        .and_then(Orientation::from_exif_chunk)
        .unwrap_or(Orientation::NoTransforms);
    Ok((&bytes[..end], orientation))
}

impl RgbImage {
    /// Decode PNG, JPEG or WebP on the calling thread, apply EXIF orientation,
    /// then convert to interleaved RGB8. Grayscale expands to three channels;
    /// alpha is discarded without compositing, matching PIL's `convert("RGB")`.
    /// Only 8-bit decoder outputs are accepted; 16-bit/HDR input is rejected.
    /// No ICC color transformation is applied. Codec rounding need not be
    /// byte-identical to Pillow for lossy formats.
    ///
    /// Static decoding selects PNG's default IDAT image (which can be an APNG
    /// poster) and WebP's first frame. This is not animated-image/video support.
    /// Header dimensions and both decoder-output/RGB byte sizes are checked
    /// before pixel allocation; see [`DecodeOptions`] for memory exclusions.
    pub fn decode(bytes: &[u8], options: DecodeOptions) -> Result<Self> {
        options.validate()?;
        ensure!(
            bytes.len() <= options.max_encoded_bytes,
            "encoded image exceeds byte limit"
        );
        let format = image::guess_format(bytes).context("unrecognized image format")?;
        ensure!(
            matches!(format, ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP),
            "image-io supports PNG, JPEG and WebP"
        );
        let (bytes, webp_orientation) = if format == ImageFormat::WebP {
            let (bytes, orientation) = webp_input(bytes)?;
            (bytes, Some(orientation))
        } else {
            (bytes, None)
        };
        let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
        let mut limits = Limits::default();
        limits.max_image_width = Some(options.max_dimension);
        limits.max_image_height = Some(options.max_dimension);
        limits.max_alloc = Some(options.max_decoded_bytes as u64);
        reader.limits(limits);
        let mut decoder = reader.into_decoder().context("invalid image header")?;
        let (width, height) = decoder.dimensions();
        ensure!(
            width > 0 && height > 0 && width <= options.max_dimension && height <= options.max_dimension,
            "image dimensions exceed limit"
        );
        ensure!(
            matches!(
                decoder.color_type(),
                ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8
            ),
            "image-io requires 8-bit pixels"
        );
        // into_decoder/from_decoder does not reserve total_bytes as reader.decode
        // does. Check it explicitly before asking DynamicImage to allocate pixels.
        ensure!(
            decoder.total_bytes() <= options.max_decoded_bytes as u64,
            "decoded image exceeds byte limit"
        );
        ensure!(
            product(&[height as usize, width as usize, 3])? <= options.max_decoded_bytes,
            "RGB8 image exceeds byte limit"
        );
        let orientation = match webp_orientation {
            Some(orientation) => orientation,
            None => decoder.orientation().context("invalid image orientation metadata")?,
        };
        let mut decoded = DynamicImage::from_decoder(decoder).context("image decoding failed")?;
        decoded.apply_orientation(orientation);
        let rgb = decoded.into_rgb8();
        Self::new([rgb.height() as usize, rgb.width() as usize], rgb.into_raw())
    }

    /// Read a regular file and decode it on the calling thread. Async callers
    /// can use their own bounded file reader and pass the resulting bytes to
    /// [`Self::decode`]. No network access or URL fetching is performed.
    pub fn open(path: impl AsRef<Path>, options: DecodeOptions) -> Result<Self> {
        options.validate()?;
        let file = File::open(path.as_ref()).with_context(|| format!("opening image {}", path.as_ref().display()))?;
        let metadata = file.metadata()?;
        ensure!(metadata.is_file(), "image input must be a regular file");
        ensure!(
            metadata.len() <= options.max_encoded_bytes as u64,
            "encoded image exceeds byte limit"
        );
        let mut bytes = Vec::new();
        // The extra byte detects growth after metadata inspection without an
        // unbounded read. decode performs the authoritative encoded-size check.
        file.take(options.max_encoded_bytes as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::decode(&bytes, options)
    }
}
