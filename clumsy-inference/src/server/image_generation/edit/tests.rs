use super::*;
use image::ImageEncoder;

const BOUNDARY: &str = "clumsy-edit-boundary";

fn multipart(parts: &[(&str, &[u8])]) -> Bytes {
    let mut body = Vec::new();
    for (name, value) in parts {
        body.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body.into()
}

#[clumsy_compute_macros::test]
async fn multipart_accepts_one_upload_with_the_openwebui_scalar_contract() -> Result<()> {
    for name in ["image", "image[]"] {
        let (_, upload) = parse_bytes(
            multipart(&[
                ("model", b"image-fixture"),
                ("prompt", b"Make it blue."),
                ("n", b"1"),
                ("size", b"64x32"),
                ("response_format", b"b64_json"),
                ("seed", b"18446744073709551615"),
                ("steps", b"2"),
                ("stream", b"false"),
                (name, b"bounded image bytes"),
            ]),
            BOUNDARY,
        )
        .await
        .map_err(|error| anyhow::anyhow!(error.message))?;
        assert_eq!(upload.len(), 1);
        assert_eq!(upload[0].bytes, b"bounded image bytes");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multipart_rejects_ambiguous_or_unsupported_fields_and_invalid_scalars() {
    for fields in [
        vec![("prompt", b"edit".as_slice())],
        vec![("image", b"image".as_slice())],
        vec![("prompt", b"edit".as_slice()), ("image", b"")],
        vec![("prompt", b"edit".as_slice()), ("image", b"a"), ("image[]", b"b")],
        vec![("prompt", b"edit".as_slice()), ("image", b"a"), ("mask", b"b")],
        vec![("prompt", b"edit".as_slice()), ("prompt", b"again"), ("image", b"a")],
        vec![("prompt", b"edit".as_slice()), ("image", b"a"), ("seed", b"-1")],
        vec![("prompt", b"edit".as_slice()), ("image", b"a"), ("steps", b"2.5")],
        vec![("prompt", b"edit".as_slice()), ("image", b"a"), ("stream", b"1")],
        vec![("prompt", b"\xff".as_slice()), ("image", b"a")],
    ] {
        assert!(
            parse_bytes(multipart(&fields), BOUNDARY).await.is_err(),
            "fields: {fields:?}"
        );
    }
    assert!(
        parse_bytes(Bytes::from_static(b"not multipart"), BOUNDARY)
            .await
            .is_err()
    );
}

#[clumsy_compute_macros::test]
async fn multipart_preserves_reference_order_and_caps_count() -> Result<()> {
    for name in ["image", "image[]"] {
        let mut fields = vec![("prompt", b"combine".as_slice())];
        fields.extend([b"background".as_slice(), b"person", b"object", b"lighting"].map(|bytes| (name, bytes)));
        let (_, uploads) = parse_bytes(multipart(&fields), BOUNDARY)
            .await
            .map_err(|error| anyhow::anyhow!(error.message))?;
        assert_eq!(
            uploads.iter().map(|upload| upload.bytes.as_slice()).collect::<Vec<_>>(),
            [b"background".as_slice(), b"person", b"object", b"lighting"]
        );
        fields.push((name, b"fifth"));
        let error = parse_bytes(multipart(&fields), BOUNDARY)
            .await
            .err()
            .expect("reference count bound");
        assert!(error.message.contains("at most four"), "{}", error.message);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multipart_caps_both_body_and_individual_fields() {
    let body = Bytes::from(vec![0; IMAGE_BODY_LIMIT + 1]);
    let error = parse_bytes(body, BOUNDARY).await.err().expect("body cap");
    assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
    let image = vec![b'x'; MAX_ENCODED_BYTES + 1];
    assert!(
        parse_bytes(multipart(&[("prompt", b"edit"), ("image", &image)]), BOUNDARY)
            .await
            .is_err()
    );
    let prompt = vec![b'x'; 32_001];
    assert!(
        parse_bytes(multipart(&[("prompt", &prompt), ("image", b"a")]), BOUNDARY)
            .await
            .is_err()
    );
}

#[test]
fn geometry_preserves_the_upstream_rounding_and_rejects_excess_after_rounding() -> Result<()> {
    assert_eq!(dimensions([100, 200], 2048, 8192)?, [32, 64]);
    assert_eq!(dimensions([1, 1], 80 * 80, 16_384)?, [64, 64]);
    assert_eq!(dimensions([1, 1], 112 * 112, 16_384)?, [128, 128]);
    assert_eq!(dimensions([100, 200], 1024 * 1024, 2 * 1024 * 1024)?, [736, 1440]);
    assert!(dimensions([100, 200], 1024 * 1024, 1024 * 1024).is_err());
    assert!(dimensions([1, 8192], 1024, 8192).is_err());
    assert!(dimensions([0, 32], 1024, 8192).is_err());
    assert!(dimensions([32, 32], usize::MAX, usize::MAX).is_err());
    for size in [
        [2048, 2048],
        [1792, 2400],
        [2400, 1792],
        [1696, 2528],
        [2528, 1696],
        [1536, 2752],
        [2752, 1536],
    ] {
        assert_eq!(dimensions(size, size[0] * size[1], 4_300_800)?, size);
    }
    assert_eq!(dimensions([512, 512], 2400 * 1792, 2080 * 2080)?, [2080, 2080]);
    assert!(dimensions([512, 512], 2400 * 1792, 4_300_800).is_err());
    Ok(())
}

fn png(size: [u32; 2], color: image::ExtendedColorType, bytes: &[u8]) -> Vec<u8> {
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(bytes, size[1], size[0], color)
        .unwrap();
    png
}

fn exif_orientation(value: u8) -> Vec<u8> {
    // Little-endian TIFF IFD with one SHORT orientation tag, as in image_io.rs.
    vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, value, 0, 0, 0, 0, 0, 0, 0,
    ]
}

#[test]
fn decoding_oriented_nonsquare_jpeg_keeps_expected_regions_and_opaque_alpha() -> Result<()> {
    // Six constant 8x8 gray tiles avoid chroma subsampling and isolate JPEG
    // rounding from orientation. Expectations come from the original palette,
    // not another decode or imageops rotation of the encoded fixture.
    let levels = [16u8, 48, 80, 112, 160, 224];
    let pixels: Vec<_> = (0..24)
        .flat_map(|y| (0..16).map(move |x| levels[y / 8 * 2 + x / 8]))
        .collect();
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 100);
    encoder.set_exif_metadata(exif_orientation(6))?;
    encoder.write_image(&pixels, 16, 24, image::ExtendedColorType::L8)?;

    let (size, rgba) = decode(&Upload {
        bytes,
        declared_format: Some(ImageFormat::Jpeg),
    })?;
    assert_eq!(size, [16, 24]); // H,W after clockwise rotation of the 16x24 source.
    assert_eq!(rgba.len(), 16 * 24 * 4);
    let rotated_tiles = [[160u8, 80, 16], [224, 112, 48]];
    // The one-level bound applies only to lossy JPEG reconstruction.
    for (index, pixel) in rgba.as_chunks::<4>().0.iter().enumerate() {
        let expected = rotated_tiles[index / 24 / 8][index % 24 / 8];
        assert!(
            pixel[..3].iter().all(|value| value.abs_diff(expected) <= 1),
            "oriented JPEG pixel {index}: {pixel:?}, expected gray {expected} within one level"
        );
        assert_eq!(pixel[3], 255, "JPEG alpha at pixel {index}");
    }
    Ok(())
}

#[test]
fn decoding_lossless_webp_preserves_rgba_and_exif_pixel_order() -> Result<()> {
    let pixels = [
        [250u8, 0, 0, 0],
        [0, 240, 0, 1],
        [0, 0, 230, 63],
        [200, 180, 0, 127],
        [0, 160, 140, 200],
        [120, 0, 100, 255],
    ];
    let raw: Vec<_> = pixels.iter().flatten().copied().collect();
    // Fixed permutations of a two-column, three-row source: unchanged,
    // horizontal reflection, and clockwise rotation. Hidden RGB at alpha=0
    // and every distinct alpha value must survive this RGBA boundary exactly.
    for (orientation, expected_size, order) in [
        (None, [3, 2], [0, 1, 2, 3, 4, 5]),
        (Some(2), [3, 2], [1, 0, 3, 2, 5, 4]),
        (Some(6), [2, 3], [4, 2, 0, 5, 3, 1]),
    ] {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut bytes);
        if let Some(value) = orientation {
            encoder.set_exif_metadata(exif_orientation(value))?;
        }
        encoder.write_image(&raw, 2, 3, image::ExtendedColorType::Rgba8)?;
        let (size, rgba) = decode(&Upload {
            bytes,
            declared_format: Some(ImageFormat::WebP),
        })?;
        let expected: Vec<_> = order.into_iter().flat_map(|index| pixels[index]).collect();
        assert_eq!(size, expected_size, "WebP orientation {orientation:?}");
        assert_eq!(rgba, expected, "WebP orientation {orientation:?}");
    }
    Ok(())
}

#[test]
fn decoding_preserves_rgba_and_rejects_mismatched_mime_paths_and_high_bit_depth() -> Result<()> {
    let rgba: Vec<_> = (0..32 * 32 * 4).map(|i| (i * 37) as u8).collect();
    let bytes = png([32, 32], image::ExtendedColorType::Rgba8, &rgba);
    let reference = prepare(
        Upload {
            bytes: bytes.clone(),
            declared_format: Some(ImageFormat::Png),
        },
        1024,
        1024,
    )
    .map_err(|error| anyhow::anyhow!(error.message))?;
    assert_eq!(reference.size(), [32, 32]);
    assert_eq!(reference.rgba(), &rgba);
    assert!(
        decode(&Upload {
            bytes,
            declared_format: Some(ImageFormat::Jpeg)
        })
        .is_err()
    );
    for bytes in [b"/tmp/reference.png".as_slice(), b"https://example.test/reference.png"] {
        assert!(
            decode(&Upload {
                bytes: bytes.to_vec(),
                declared_format: None
            })
            .is_err()
        );
    }
    let bytes = png([1, 1], image::ExtendedColorType::L16, &[0, 0]);
    assert!(
        decode(&Upload {
            bytes,
            declared_format: None
        })
        .unwrap_err()
        .to_string()
        .contains("8-bit")
    );
    Ok(())
}

#[test]
fn decoding_checks_the_rgba_extent_before_conversion() {
    let bytes = png([4096, 2049], image::ExtendedColorType::L8, &vec![0; 4096 * 2049]);
    let error = decode(&Upload {
        bytes,
        declared_format: None,
    })
    .unwrap_err();
    assert!(error.to_string().contains("RGBA8 image exceeds"), "{error:#}");
    let bytes = png(
        [1, MAX_SOURCE_SIDE + 1],
        image::ExtendedColorType::L8,
        &vec![0; MAX_SOURCE_SIDE as usize + 1],
    );
    assert!(
        decode(&Upload {
            bytes,
            declared_format: None
        })
        .is_err()
    );
}

#[test]
fn native_resolution_png_remains_an_admissible_edit_source() -> Result<()> {
    let size = [1792, 2400];
    let pixels = [12, 34, 56, 255].repeat(size[0] * size[1]);
    assert!(pixels.len() > 16 * 1024 * 1024);
    let bytes = png(size.map(|side| side as u32), image::ExtendedColorType::Rgba8, &pixels);
    let (actual, rgba) = decode(&Upload {
        bytes,
        declared_format: Some(ImageFormat::Png),
    })?;
    assert_eq!(actual, size);
    assert_eq!(rgba, pixels);
    Ok(())
}

#[test]
fn webp_metadata_uses_only_checked_borrowed_top_level_payloads() {
    let mut bytes = b"RIFF\x0c\0\0\0WEBPEXIF\xff\xff\xff\xff".to_vec();
    assert!(webp_input(&bytes).is_err());
    bytes[4..8].copy_from_slice(&13u32.to_le_bytes());
    bytes[16..20].copy_from_slice(&1u32.to_le_bytes());
    bytes.push(0);
    assert!(webp_input(&bytes).is_err(), "odd chunks require RIFF padding");
}
