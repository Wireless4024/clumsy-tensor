use super::*;

#[test]
fn exact_read_retains_partial_progress_padding_and_diagnostics() {
    clumsy_runtime::block_on(async {
        let path = std::env::temp_dir().join(format!("clumsy-archive-partial-{}", std::process::id()));
        struct Remove(std::path::PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _remove = Remove(path.clone());
        std::fs::write(&path, b"ab").unwrap();
        let file = File::from(clumsy_runtime::fs::StdFile::open(&path).await.unwrap());
        let options = IoOptions {
            provider: IoProvider::Portable,
            policy: IoPolicy::Staged,
        };
        for destination in [0..5, 2..7] {
            let mut bytes = vec![9; 8];
            let pointer = bytes.as_ptr();
            let start = destination.start;
            let error = read_exact_into(&file, 0, &mut bytes, destination, options, None)
                .await
                .unwrap_err();
            let report = failure_report(&error, options, 5);
            assert_eq!((report.requested_bytes, report.completed_bytes), (5, 2));
            assert_eq!(report.requested, options);
            assert!(report.submitted);
            assert_eq!(report.route, IoRoute::PortableHost);
            assert_eq!(&bytes[start..start + 2], b"ab");
            assert_eq!(bytes.as_ptr(), pointer);
            assert!(bytes[..start].iter().chain(&bytes[start + 2..]).all(|&byte| byte == 9));
            let mut stats = SourceIoStats::default();
            stats.record(report, true);
            assert_eq!(
                (
                    stats.requests,
                    stats.errors,
                    stats.completed_bytes,
                    stats.portable_bytes
                ),
                (1, 1, 2, 2)
            );
        }
        let mut scratch = vec![b'a', b'b', 9, 9, 9];
        let mut caller = [7; 5];
        Destination::Borrowed(&mut caller, &mut scratch).publish(2);
        assert_eq!(caller, [b'a', b'b', 7, 7, 7]);
    });
}
