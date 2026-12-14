//! Reconstruct the coordinate arrays in the HF fixtures from processor metadata.
use clumsy_nn::{
    Device,
    Result,
    Tensor,
};
use clumsy_transformer::image::ImagePlan;

pub async fn qwen_grid(plan: &ImagePlan) -> Result<Tensor> {
    let grids: Vec<_> = plan
        .images()
        .iter()
        .flat_map(|g| {
            let [h, w] = g.patch_grid;
            [1, h as i64, w as i64]
        })
        .collect();
    Tensor::from_slice_on(&grids, &[plan.images().len(), 3], &Device::Cpu).await
}

pub async fn gemma_positions(plan: &ImagePlan) -> Result<Tensor> {
    let padded = plan.pixel_shape()[1];
    let positions: Vec<_> = plan
        .images()
        .iter()
        .flat_map(|g| {
            let width = g.patch_grid[1];
            (0..padded).flat_map(move |i| {
                if i < g.patch_rows {
                    [(i % width) as i64, (i / width) as i64]
                } else {
                    [-1, -1]
                }
            })
        })
        .collect();
    Tensor::from_slice_on(&positions, &[plan.images().len(), padded, 2], &Device::Cpu).await
}
