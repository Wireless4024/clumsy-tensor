use clumsy_gpu_driver::file_io::*;
use std::{
    fs,
    io::Read,
    path::PathBuf,
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> std::io::Result<Self> {
        let base = std::env::var_os("CLUMSY_IO_FIXTURE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = base.join(format!("clumsy-file-io-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        let result = Self(path);
        fs::write(
            result.0.join("source.bin"),
            (0..8192).map(|i| ((i * 13 + 7) % 256) as u8).collect::<Vec<_>>(),
        )?;
        Ok(result)
    }
    fn open(&self) -> fs::File {
        fs::File::open(self.0.join("source.bin")).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn portable_ranges_preserve_extents_and_source_generation() -> Result<(), Box<dyn std::error::Error>> {
    clumsy_runtime::block_on(async {
        use clumsy_runtime::fs::{
            File,
            ReadRequest,
            StdFile,
        };
        let fixture = Fixture::new("portable")?;
        let file = File::from(StdFile::open(&fixture.0.join("source.bin")).await?);
        let expected = file.metadata().await?;
        let read = ReadRequest::new((), file.clone(), 7, vec![99; 17])
            .checked(expected)
            .read()
            .await;
        let report = IoReport::from_read(IoOptions::default(), &read);
        read.result?;
        assert!(
            read.buffer
                .iter()
                .copied()
                .eq((7..24).map(|i| ((i * 13 + 7) % 256) as u8))
        );
        assert_eq!(report.completed_bytes, 17);
        assert_eq!(report.provider, IoProvider::Portable);
        assert_eq!(report.direct, Some(false));
        for offset in [u64::MAX, 8190] {
            let read = ReadRequest::new((), file.clone(), offset, vec![99; 17])
                .checked(expected)
                .read()
                .await;
            assert!(read.result.is_err());
            let report = IoReport::from_read(IoOptions::default(), &read);
            assert!(!report.submitted);
            assert_eq!(report.route, IoRoute::NotSubmitted);
            assert_eq!(report.direct, None);
            assert_eq!(report.io, clumsy_runtime::fs::IoStats::default());
        }
        fs::OpenOptions::new()
            .write(true)
            .open(fixture.0.join("source.bin"))?
            .set_len(4)?;
        let read = ReadRequest::new((), file, 0, vec![99; 4])
            .checked(expected)
            .read()
            .await;
        assert!(read.result.is_err());
        assert_eq!(read.completed_bytes, 0);
        Ok(())
    })
}
#[test]
fn direct_required_is_rejected_before_any_file_is_opened() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("selection")?;
    for provider in [IoProvider::Auto, IoProvider::Portable] {
        let error = IoOptions {
            provider,
            policy: IoPolicy::DirectRequired,
        }
        .validate()
        .unwrap_err();
        assert!(!error.report.submitted);
        assert_eq!(error.report.route, IoRoute::NotSubmitted);
        assert_eq!(error.report.completed_bytes, 0);
    }
    let mut bytes = Vec::new();
    let mut file = fixture.open();
    file.read_to_end(&mut bytes)?;
    assert_eq!(bytes.len(), 8192);
    Ok(())
}
