#![cfg(feature = "image-io")]
//! Observe a bounded malicious metadata request without inducing a large OOM.
use clumsy_transformer::image::{
    DecodeOptions,
    RgbImage,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    sync::atomic::{
        AtomicBool,
        AtomicUsize,
        Ordering,
    },
};

struct ObservedAllocator;
static TRACK: AtomicBool = AtomicBool::new(false);
static LARGEST: AtomicUsize = AtomicUsize::new(0);
fn record(size: usize) {
    if TRACK.load(Ordering::Relaxed) {
        LARGEST.fetch_max(size, Ordering::Relaxed);
    }
}
// SAFETY: every allocation and deallocation delegates unchanged to System;
// observation uses only nonallocating atomics and never changes pointer layouts.
unsafe impl GlobalAlloc for ObservedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller provides the allocation layout required by System.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: same delegation contract as alloc, with zero initialization.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller retains System's pointer/layout deallocation contract.
        unsafe {
            System.dealloc(ptr, layout);
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        // SAFETY: the caller retains System's pointer/layout/size realloc contract.
        unsafe { System.realloc(ptr, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: ObservedAllocator = ObservedAllocator;

#[test]
fn malformed_webp_metadata_does_not_allocate_declared_ranges() {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&38u32.to_le_bytes());
    bytes.extend_from_slice(b"WEBPVP8X");
    bytes.extend_from_slice(&10u32.to_le_bytes());
    bytes.extend_from_slice(&[8, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    bytes.extend_from_slice(b"VP8L");
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(b"EXIF");
    // One MiB is large enough to identify the dependency's allocation path,
    // while keeping a regression safe to execute without exhausting the host.
    bytes.extend_from_slice(&(1024u32 * 1024).to_le_bytes());
    assert_eq!(bytes.len(), 46);
    // The decoder also discovers arbitrary first-frame subchunk kinds, even
    // when the VP8X animation flag is clear. The enclosing ANMF extent is valid.
    let mut nested = bytes[..38].to_vec();
    nested[20] = 0;
    nested.extend_from_slice(b"ANMF");
    nested.extend_from_slice(&24u32.to_le_bytes());
    nested.extend_from_slice(&[0; 16]);
    nested.extend_from_slice(&bytes[38..]);
    nested[4..8].copy_from_slice(&62u32.to_le_bytes());
    assert_eq!(nested.len(), 70);
    // The dependency's second subchunk scan does not seek past ALPH's payload.
    // A fake header in that payload therefore bypasses a nominal nested walk.
    let mut embedded = bytes[..38].to_vec();
    embedded[20] = 0;
    embedded.extend_from_slice(b"ANMF");
    embedded.extend_from_slice(&40u32.to_le_bytes());
    embedded.extend_from_slice(&[0; 16]);
    embedded.extend_from_slice(b"ALPH");
    embedded.extend_from_slice(&8u32.to_le_bytes());
    embedded.extend_from_slice(&bytes[38..]);
    embedded.extend_from_slice(b"VP8 ");
    embedded.extend_from_slice(&0u32.to_le_bytes());
    embedded[4..8].copy_from_slice(&78u32.to_le_bytes());
    assert_eq!(embedded.len(), 86);
    // The declared payload fits, but an odd chunk also needs a RIFF padding byte.
    let unpadded = b"RIFF\x0d\0\0\0WEBPEXIF\x01\0\0\0\0";
    let error = RgbImage::decode(unpadded, DecodeOptions::default()).expect_err("missing RIFF padding");
    assert_eq!(error.to_string(), "WebP chunk exceeds RIFF extent");
    let mut observations = Vec::with_capacity(3);
    for bytes in [bytes, nested, embedded] {
        LARGEST.store(0, Ordering::Relaxed);
        TRACK.store(true, Ordering::Relaxed);
        let result = RgbImage::decode(&bytes, DecodeOptions::default());
        TRACK.store(false, Ordering::Relaxed);
        observations.push((bytes.len(), LARGEST.load(Ordering::Relaxed), result.is_err()));
    }
    eprintln!("WEBP_METADATA_ALLOCATIONS {observations:?}");
    assert!(
        observations
            .iter()
            .all(|&(_, largest, rejected)| rejected && largest < 64 * 1024),
        "(input bytes, largest allocation, rejected): {observations:?}"
    );
}
