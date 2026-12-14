#![cfg(feature = "image-io")]
use clumsy_transformer::image::{
    DecodeOptions,
    RgbImage,
};
use image::{
    DynamicImage,
    ImageBuffer,
    ImageEncoder,
    ImageFormat,
    Luma,
    Rgba,
};
use std::io::Cursor;

fn encode(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut data = Cursor::new(Vec::new());
    image.write_to(&mut data, format).unwrap();
    data.into_inner()
}
fn exif_orientation(value: u8) -> Vec<u8> {
    // Little-endian TIFF IFD with one SHORT orientation tag.
    vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, value, 0, 0, 0, 0, 0, 0, 0,
    ]
}
#[test]
fn png_and_webp_drop_alpha_and_keep_rgb_pixel_values() -> anyhow::Result<()> {
    let pixels = vec![255, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255, 7, 13, 29, 1];
    let input = DynamicImage::ImageRgba8(ImageBuffer::<Rgba<u8>, _>::from_raw(2, 2, pixels).unwrap());
    for format in [ImageFormat::Png, ImageFormat::WebP] {
        let output = RgbImage::decode(&encode(&input, format), DecodeOptions::default())?;
        assert_eq!(output.size(), [2, 2]);
        assert_eq!(output.pixels(), [255, 0, 0, 0, 255, 0, 0, 0, 255, 7, 13, 29]);
    }
    let input = DynamicImage::ImageLuma8(ImageBuffer::<Luma<u8>, _>::from_raw(2, 1, vec![13, 201]).unwrap());
    assert_eq!(
        RgbImage::decode(&encode(&input, ImageFormat::Png), DecodeOptions::default())?.pixels(),
        [13, 13, 13, 201, 201, 201]
    );
    Ok(())
}
#[test]
fn jpeg_exif_orientation_precedes_rgb_output() -> anyhow::Result<()> {
    let pixels = [250, 0, 0, 0, 240, 0, 0, 0, 230, 200, 180, 0, 0, 160, 140, 120, 0, 100];
    let mut jpeg = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100);
    encoder.set_exif_metadata(exif_orientation(6))?;
    encoder.write_image(&pixels, 2, 3, image::ExtendedColorType::Rgb8)?;
    let raw = image::load_from_memory(&jpeg)?.into_rgb8();
    let output = RgbImage::decode(&jpeg, DecodeOptions::default())?;
    assert_eq!(output.size(), [2, 3]);
    assert_eq!(output.pixels(), image::imageops::rotate90(&raw).into_raw());
    Ok(())
}
#[test]
fn webp_top_level_exif_preserves_rotation_and_mirroring() -> anyhow::Result<()> {
    let pixels = [250, 0, 0, 0, 240, 0, 0, 0, 230, 200, 180, 0, 0, 160, 140, 120, 0, 100];
    for (orientation, size, order) in [(2, [3, 2], [1, 0, 3, 2, 5, 4]), (6, [2, 3], [4, 2, 0, 5, 3, 1])] {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut bytes);
        encoder.set_exif_metadata(exif_orientation(orientation))?;
        encoder.write_image(&pixels, 2, 3, image::ExtendedColorType::Rgb8)?;
        let output = RgbImage::decode(&bytes, DecodeOptions::default())?;
        let expected = order
            .into_iter()
            .flat_map(|i| pixels[i * 3..i * 3 + 3].iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(output.size(), size);
        assert_eq!(output.pixels(), expected);
    }
    Ok(())
}
#[test]
fn decode_rejects_unsupported_precision_truncation_and_resource_limits() -> anyhow::Result<()> {
    let input = DynamicImage::ImageLuma8(ImageBuffer::<Luma<u8>, _>::from_raw(2, 2, vec![1, 2, 3, 4]).unwrap());
    let png = encode(&input, ImageFormat::Png);
    for options in [
        DecodeOptions {
            max_encoded_bytes: png.len() - 1,
            ..Default::default()
        },
        DecodeOptions {
            max_decoded_bytes: 11,
            ..Default::default()
        },
        DecodeOptions {
            max_dimension: 1,
            ..Default::default()
        },
        DecodeOptions {
            max_encoded_bytes: 0,
            ..Default::default()
        },
    ] {
        assert!(RgbImage::decode(&png, options).is_err());
    }
    assert!(RgbImage::decode(&png[..png.len() / 2], DecodeOptions::default()).is_err());
    assert!(RgbImage::decode(b"not an image", DecodeOptions::default()).is_err());
    let input = DynamicImage::ImageLuma16(ImageBuffer::<Luma<u16>, _>::from_raw(1, 1, vec![12345]).unwrap());
    assert!(RgbImage::decode(&encode(&input, ImageFormat::Png), DecodeOptions::default()).is_err());
    let path = std::env::temp_dir().join(format!("clumsy-image-io-{}.png", std::process::id()));
    std::fs::write(&path, &png)?;
    let result = RgbImage::open(&path, DecodeOptions::default());
    std::fs::remove_file(&path)?;
    assert_eq!(result?.pixels(), [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
    Ok(())
}
