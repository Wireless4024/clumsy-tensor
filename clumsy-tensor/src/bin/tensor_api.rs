use clumsy_tensor::{
    Device,
    DeviceSelector,
    Tensor,
};

fn main() -> clumsy_tensor::Result<()> {
    let selector = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "cpu".into())
        .parse::<DeviceSelector>()?;
    let device = selector.open()?;
    #[cfg(feature = "fastrace")]
    fastrace::set_reporter(
        fastrace::collector::ConsoleReporter,
        fastrace::collector::Config::default(),
    );
    let work = async {
        let value = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2])?
            .to_device(&device)
            .await?;
        let double = value.add(&value).await?;
        let output = double.to_device(&Device::Cpu).await?;
        assert_eq!(output.as_slice::<f32>()?, &[2., 4., 6., 8.]);
        println!("{selector}: {:?}", output.as_slice::<f32>()?);
        Ok(())
    };
    clumsy_tensor::block_on(async {
        #[cfg(feature = "fastrace")]
        let work = fastrace::future::FutureExt::in_span(
            work,
            fastrace::Span::enter_with_local_parent("clumsy.example.tensor_api").with_property(|| ("elements", "4")),
        );
        let result = work.await;
        #[cfg(feature = "fastrace")]
        clumsy_tensor::profiling::drain_gpu().await;
        result
    })
}
