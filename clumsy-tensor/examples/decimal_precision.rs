//! CPU Verlet comparison. Pipe the JSON to `examples/verify_decimal_precision.py`
//! to compare the stored results with exact arithmetic at the same timestep.
use anyhow::ensure;
use clumsy_compute::BigDecimal;
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
    TensorPool,
    dynamics::verlet_step,
    no_grad,
};
use serde_json::json;
use std::fmt::Display;
use std::time::Instant;

const BATCH: usize = 64;
const STEPS: usize = 32;
const ROUNDS: usize = 12;

struct Oscillators {
    q: Tensor,
    p: Tensor,
    h: Tensor,
    pool: TensorPool,
}

impl Oscillators {
    async fn new(dtype: DType) -> Result<Self> {
        // Import the same F64 data once. These dyadic inputs are exact at all three widths.
        let q = std::array::from_fn::<_, BATCH, _>(|i| (i + 1) as f64 / BATCH as f64);
        Ok(Self {
            q: Tensor::from_slice(&q, &[BATCH])?.to_dtype(dtype).await?,
            p: Tensor::from_slice(&[0f64; BATCH], &[BATCH])?.to_dtype(dtype).await?,
            h: Tensor::from_slice(&[1. / STEPS as f64], &[])?.to_dtype(dtype).await?,
            pool: TensorPool::new(1 << 20),
        })
    }

    async fn rollout(&self) -> Result<(Tensor, Tensor)> {
        // H = (q² + p²)/2, so both gradients are the identity.
        async fn gradient(x: &Tensor) -> Result<Tensor> {
            Ok(x.clone())
        }
        let (mut q, mut p) = (self.q.clone(), self.p.clone());
        for _ in 0..STEPS {
            (q, p) = verlet_step(&q, &p, &self.h, gradient, gradient).await?;
        }
        Ok((q, p))
    }
}

// Decimal Display is exact; the F64 string round-trips to the stored bits.
fn values(t: &Tensor) -> Result<Vec<String>> {
    fn strings(data: &[impl Display]) -> Vec<String> {
        data.iter().map(ToString::to_string).collect()
    }
    Ok(match t.dtype() {
        DType::F64 => strings(&t.as_slice::<f64>()?),
        DType::DECIMAL128 => strings(&t.as_slice::<BigDecimal<3>>()?),
        DType::DECIMAL512 => strings(&t.as_slice::<BigDecimal<15>>()?),
        _ => unreachable!(),
    })
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let cases = [
        ("F64", Oscillators::new(DType::F64).await?),
        ("DECIMAL128", Oscillators::new(DType::DECIMAL128).await?),
        ("DECIMAL512", Oscillators::new(DType::DECIMAL512).await?),
    ];
    let mut report = json!({"steps": STEPS, "batch": BATCH});
    let mut samples = [[0; ROUNDS]; 3];
    for (_, case) in &cases {
        drop(case.pool.scope(no_grad(case.rollout())).await?);
    }
    let warm = cases.each_ref().map(|(_, case)| case.pool.stats());

    // Balance position and order within each group of six paired rounds.
    let orders = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2]];
    for round in 0..ROUNDS {
        for i in orders[round % orders.len()] {
            let (name, case) = &cases[i];
            let start = Instant::now();
            let (q, p) = case.pool.scope(no_grad(case.rollout())).await?;
            samples[i][round] = start.elapsed().as_nanos();
            if round + 1 == ROUNDS {
                let input_bytes = [&case.q, &case.p, &case.h]
                    .into_iter()
                    .map(|t| t.storage().num_bytes())
                    .sum::<usize>();
                report[*name] = json!({
                    "q": values(&q)?, "p": values(&p)?, "ns": samples[i],
                    "input_bytes": input_bytes, "pool_bytes": warm[i].cached_bytes,
                });
            }
            // Only an idle pool counts all retained output backing, including the final state.
            drop((q, p));
            let stats = case.pool.stats();
            ensure!(stats.misses == warm[i].misses && stats.cached_bytes == warm[i].cached_bytes);
        }
    }
    println!("{report}");
    Ok(())
}
