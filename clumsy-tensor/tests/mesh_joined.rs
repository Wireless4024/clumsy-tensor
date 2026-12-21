//! Regions whose coordinates run in the members of a gang, in session over loopback TCP.

use std::rc::Rc;

use clumsy_tensor::mesh::{
    Declared,
    GangExchange,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    RegionOutput,
    ValueLabel,
    dry_run,
    follow,
};
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    StorageFormat,
    Tensor,
};

#[path = "common/gang.rs"]
mod gang;

const SLICE: MeshAxis = MeshAxis::Slice;

fn two() -> MeshShape {
    MeshShape::new(1, 1, 2).unwrap()
}

/// A value pinned at the second slice, handed to the first.
async fn handed_over([value]: [MeshValue; 1]) -> Result<[RegionOutput; 1]> {
    Ok([RegionOutput::from(value.broadcast_from(SLICE, 1).await?)])
}

fn pinned() -> Declared {
    let label = ValueLabel {
        layout: MeshLayout::at(two(), MeshCoord::new(0, 0, 1)).unwrap(),
        dims: [3].into(),
        format: StorageFormat::Dense(DType::F64),
    };
    Declared { label, tracked: false }
}

async fn values(tensor: &Tensor) -> Result<Vec<f64>> {
    let dense = cat(&[tensor.clone()][..], 0).await?;
    Ok(dense.as_slice::<f64>()?.to_vec())
}

#[test]
fn a_value_is_handed_over_between_members() {
    let value = Tensor::from_slice(&[1.5f64, -2., 4.], &[3]).unwrap();
    let handed = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
        let plan = Rc::new(dry_run(two(), [pinned()], handed_over).await?);
        exchange.agree(&plan).await?;
        exchange.start().await?;
        let coord = exchange.coord();
        let holds = coord == MeshCoord::new(0, 0, 1);
        let inputs = [holds.then(|| value.clone())];
        let run = follow(&plan, coord, 7, &Device::Cpu, exchange, inputs, handed_over).await?;
        let [handed] = run.into_outputs();
        values(&handed.expect("the value lives at both slices")).await
    });
    assert_eq!(handed.len(), 2);
    for handed in handed {
        assert_eq!(handed.unwrap(), [1.5, -2., 4.]);
    }
}

#[test]
fn another_pass_is_refused_naming_both_keys() {
    let value = Tensor::from_slice(&[1f64, 2., 3.], &[3]).unwrap();
    let mut ended = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
        let plan = Rc::new(dry_run(two(), [pinned()], handed_over).await?);
        exchange.agree(&plan).await?;
        exchange.start().await?;
        let coord = exchange.coord();
        let slice = coord.index(SLICE);
        let inputs = [(slice == 1).then(|| value.clone())];
        // The two members do not mean the same pass.
        let pass = 7 + u64::from(slice);
        follow(&plan, coord, pass, &Device::Cpu, exchange, inputs, handed_over)
            .await
            .map(drop)
    });
    let sent = ended.pop().unwrap().unwrap_err();
    // The route's own error stays under the retelling.
    let route = sent.downcast_ref::<std::io::Error>().and_then(std::io::Error::get_ref);
    assert!(route.is_some_and(|inner| inner.is::<clumsy_runtime::gang::Mismatch>()));
    let sent = sent.to_string();
    assert!(sent.contains("slot 0 waits for ExchangeKey { pass: 7,"), "{sent}");
    assert!(sent.contains("and is sent ExchangeKey { pass: 8,"), "{sent}");
    ended.pop().unwrap().unwrap_err();
}

#[test]
fn another_plan_is_refused_before_the_gang_starts() {
    let ended = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
        // The second member derives a row that tracks the value.
        let tracked = exchange.coord().index(SLICE) == 1;
        let declared = Declared { tracked, ..pinned() };
        let plan = dry_run(two(), [declared], handed_over).await?;
        exchange.agree(&plan).await?;
        exchange.start().await
    });
    for (slot, ended) in ended.into_iter().enumerate() {
        let ended = ended.unwrap_err();
        let refused = ended
            .downcast_ref::<std::io::Error>()
            .and_then(clumsy_runtime::gang::refusal);
        let told = refused.expect("a refusal").to_string();
        assert_eq!(
            told,
            format!("slot {} holds another plan digest than slot {slot}", 1 - slot)
        );
    }
}
