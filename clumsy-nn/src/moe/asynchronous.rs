//! Awaitable completion for serial and pipelined routing.
use super::RoutedOutput;
use crate::{
    Device,
    Result,
};
// Retain final output independently of the waiter through the recorded use.
pub(super) async fn finish(result: RoutedOutput, owner: &Device) -> Result<RoutedOutput> {
    match owner {
        Device::Cpu => Ok(result),
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => Ok(device.stream().completion()?.retain(result).await?),
        #[cfg(feature = "hip")]
        Device::Hip(device) => Ok(device.stream().completion()?.retain(result).await?),
        other => anyhow::bail!("cannot await routed output on unsupported device {other}"),
    }
}
