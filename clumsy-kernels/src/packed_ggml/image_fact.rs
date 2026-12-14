use crate::{
    ImageFact,
    ImageReader,
};
use anyhow::Result;
use clumsy_compute::image::I8Mmq;

/// Native integer MMQ support advertised by this selected executable.
pub struct NativeI8Mmq;
impl ImageFact for NativeI8Mmq {
    type Value = bool;
    fn read(image: &ImageReader<'_>) -> Result<bool> {
        Ok(image
            .manifest()?
            .is_some_and(|record| record.capabilities.mmq != I8Mmq::None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Target,
        module_runtime::test_gpu,
    };

    fn read(record: Option<&clumsy_compute::image::ImageManifest<std::string::String>>) -> Result<bool> {
        NativeI8Mmq::read(&ImageReader {
            module: "ggml",
            target: &Target::Gfx("gfx1201".into()),
            gpu: test_gpu(clumsy_compute::launch::Backend::Hip),
            bytes: &[],
            manifest: &|| Ok(record),
            sections: Some(&|_| panic!("MMQ uses the common manifest")),
            exports: &|_| panic!("MMQ facts need no native export probe"),
        })
    }

    #[test]
    fn image_fact_mmq_projects_the_record_without_native_queries() {
        use clumsy_compute::image::{
            Capabilities,
            ImageBackend,
            ImageManifest,
        };
        assert!(!read(None).unwrap());
        for mmq in [I8Mmq::None, I8Mmq::Cuda, I8Mmq::Hip2Words, I8Mmq::Hip4Words] {
            let cuda = mmq == I8Mmq::Cuda;
            let record = ImageManifest {
                backend: if cuda { ImageBackend::Cuda } else { ImageBackend::Hip },
                cpu: if cuda { "sm_80" } else { "gfx1201" },
                ptx: cuda.then_some(88),
                wave: 32,
                target_features: "",
                compute_features: "",
                package_features: None,
                capabilities: Capabilities {
                    mmq,
                    ..Capabilities::NONE
                },
            }
            .map_strings(std::string::String::from);
            assert_eq!(read(Some(&record)).unwrap(), mmq != I8Mmq::None);
        }
    }
}
