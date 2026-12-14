#![cfg(all(target_os = "linux", feature = "hip"))]

use clumsy_gpu_driver::{
    Device,
    Hip,
};
use std::rc::Rc;

#[test]
#[ignore = "requires a CPU-mappable HIP DMA-BUF export"]
fn owned_export_leases_only_the_selected_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let stream = Device::<Hip>::new(0)?.new_stream()?;
    let original = stream.clone_htod(&[0x11u8; 8192])?;
    let allocation = Rc::downgrade(original.allocation());
    let view = original.slice(123..4219)?;
    let mut export = view.export_dma_buf()?;
    assert_eq!(export.num_bytes(), 4096);
    assert!(export.offset() >= 123);
    assert!(view.export_dma_buf().is_err());
    assert!(original.device_ptr(&stream).is_err());
    assert!(original.slice(0..123)?.device_ptr(&stream).is_ok());
    drop(view);
    export.write_from_host(&[0x22; 4096])?;
    export.write_from_host(&[0x33; 4096])?;
    export.close()?;
    let mut expected = [0x11; 8192];
    expected[123..4219].fill(0x33);
    assert_eq!(stream.clone_dtoh(&original)?, expected);

    let mut export = original.export_dma_buf()?;
    drop(original);
    assert!(allocation.upgrade().is_some());
    export.write_from_host(&[0x44; 8192])?;
    drop(export);
    assert!(allocation.upgrade().is_none());
    Ok(())
}
