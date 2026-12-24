//! Regions whose coordinates run in the members of a gang, in session over loopback TCP.

use std::rc::Rc;

use clumsy_runtime::gang::EXIT_REFUSED;
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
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
    World,
    dry_run,
    exit_status,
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
use futures_util::future::try_join_all;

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
    pinned_at(1, 3)
}

/// A value of `elements` elements that lives at the slice `at`.
fn pinned_at(at: u32, elements: usize) -> Declared {
    let label = ValueLabel {
        layout: MeshLayout::at(two(), MeshCoord::new(0, 0, at)).unwrap(),
        dims: [elements].into(),
        format: StorageFormat::Dense(DType::F64),
    };
    Declared { label, tracked: false }
}

/// More elements than two chunks of a route hold, and a few that fill no chunk.
const LONG: usize = (9 << 20) / 8 + 3;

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
fn a_value_of_several_chunks_is_handed_over_whole() {
    let long: Vec<f64> = (0..LONG).map(|at| at as f64 * 0.5 - 7.).collect();
    let value = Tensor::from_slice(&long, &[LONG]).unwrap();
    let handed = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
        let plan = Rc::new(dry_run(two(), [pinned_at(1, LONG)], handed_over).await?);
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
        assert!(handed.unwrap() == long, "the value of {LONG} elements differs");
    }
}

/// A view that begins inside its storage is read from there. A view that is not contiguous
/// and an element type that is not any bytes of its extent cross as bytes that the sender
/// copies out, and a landing takes what it is sent whichever way its sender chose.
#[test]
fn a_value_is_handed_over_whatever_its_storage_is() {
    let whole = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6., 7., 8.], &[2, 4]).unwrap();
    let of = |bytes: &[u8], dtype, elements| {
        clumsy_tensor::block_on(from_le_bytes(bytes, dtype, &[elements], &Device::Cpu)).unwrap()
    };
    let two_limbs = std::num::NonZeroU32::new(2).unwrap();
    let limbs: Vec<u8> = [1.5f64, 1e-20, -2., 0., 0.25, -1e-30]
        .iter()
        .flat_map(|limb| limb.to_le_bytes())
        .collect();
    let cases = [
        // A contiguous view that begins inside its storage.
        whole.narrow(0, 1, 1).unwrap(),
        // A view that is not contiguous.
        whole.transpose(0, 1).unwrap(),
        // An element type of which not every byte is a value, and one that no other type's
        // storage is read as.
        of(&[1, 15, 0, 9], DType::F4E2M1FN, 4),
        of(&[1, 2, 3, 250, 251, 252], DType::U24, 2),
        // Bytes, and an element of several limbs.
        Tensor::from_slice(&[7u8, 0, 255], &[3]).unwrap(),
        of(&limbs, DType::FloatExpansion64 { limbs: two_limbs }, 3),
    ];
    for value in cases {
        let sent = clumsy_tensor::block_on(to_le_bytes(&value)).unwrap();
        let label = ValueLabel {
            layout: MeshLayout::at(two(), MeshCoord::new(0, 0, 1)).unwrap(),
            dims: value.shape().into(),
            format: StorageFormat::Dense(value.dtype()),
        };
        let handed = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
            let declared = Declared {
                label: label.clone(),
                tracked: false,
            };
            let plan = Rc::new(dry_run(two(), [declared], handed_over).await?);
            exchange.agree(&plan).await?;
            exchange.start().await?;
            let coord = exchange.coord();
            let holds = coord == MeshCoord::new(0, 0, 1);
            let inputs = [holds.then(|| value.clone())];
            let run = follow(&plan, coord, 7, &Device::Cpu, exchange, inputs, handed_over).await?;
            let [handed] = run.into_outputs();
            let handed = handed.expect("the value lives at both slices");
            assert_eq!((handed.dtype(), handed.shape()), (value.dtype(), value.shape()));
            // What landed is storage of its own element type, as an import of bytes gives.
            assert_eq!(handed.storage().format(), StorageFormat::Dense(value.dtype()));
            to_le_bytes(&handed).await
        });
        assert_eq!(handed.len(), 2);
        for handed in handed {
            assert_eq!(handed.unwrap(), sent, "{:?} of {:?}", value.dtype(), value.shape());
        }
    }
}

/// CUDA runs one slice and HIP the other. A value of several chunks leaves the card it is on
/// for the slots of the route, and lands on the other card from them, either way.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires a CUDA and a HIP owner"]
fn a_value_of_several_chunks_crosses_between_two_kinds_of_card() {
    let long: Vec<f64> = (0..LONG).map(|at| at as f64 * 0.5 - 7.).collect();
    let value = Tensor::from_slice(&long, &[LONG]).unwrap();
    for from in [0, 1] {
        let handed_from = async move |[value]: [MeshValue; 1]| -> Result<[RegionOutput; 1]> {
            Ok([RegionOutput::from(value.broadcast_from(SLICE, from).await?)])
        };
        let handed = gang::gang_of(two(), async |exchange: Rc<GangExchange>| {
            let plan = Rc::new(dry_run(two(), [pinned_at(from, LONG)], handed_from).await?);
            exchange.agree(&plan).await?;
            exchange.start().await?;
            let coord = exchange.coord();
            let slice = coord.index(SLICE);
            let device: Device = ["cuda", "hip"][slice as usize].parse()?;
            let held = if slice == from {
                Some(value.to_device(&device).await?)
            } else {
                None
            };
            let run = follow(&plan, coord, 7, &device, exchange, [held], handed_from).await?;
            let [handed] = run.into_outputs();
            let handed = handed.expect("the value lives at both slices");
            // What came over the route stayed on the card of the member it came to.
            assert!(handed.device().same_device(&device.as_ref()), "{:?}", handed.device());
            values(&handed.to_device(&Device::Cpu).await?).await
        });
        assert_eq!(handed.len(), 2);
        for handed in handed {
            assert!(handed.unwrap() == long, "the value from slice {from} differs");
        }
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
        assert_eq!(exit_status(&ended), EXIT_REFUSED);
    }
}

#[clumsy_compute_macros::test]
async fn a_process_alone_is_a_world_of_its_own() -> Result<()> {
    // No launcher handed the tests a bootstrap.
    let world = World::enter(two(), &Device::Cpu).await?;
    assert_eq!(world.coords().len(), 2);
    let plan = Rc::new(dry_run(two(), [pinned()], handed_over).await?);
    world.agree(&plan).await?;
    world.start().await?;
    let value = Tensor::from_slice(&[0.5f64, 8., -1.], &[3])?;
    let slices = world.coords().into_iter().map(|coord| {
        let inputs = [(coord.index(SLICE) == 1).then(|| value.clone())];
        follow(&plan, coord, 3, &Device::Cpu, world.exchange(), inputs, handed_over)
    });
    for run in try_join_all(slices).await? {
        let [handed] = run.into_outputs();
        assert_eq!(
            values(&handed.expect("the value lives at both slices")).await?,
            [0.5, 8., -1.]
        );
    }
    world.finish().await?;

    // A region the dry run refuses is refused in every attempt, and any other failure is not.
    let from_nowhere = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value.broadcast_from(SLICE, 0).await?)]);
    let refused = dry_run(two(), [pinned()], from_nowhere).await.unwrap_err();
    assert_eq!(exit_status(&refused), EXIT_REFUSED);
    assert_eq!(exit_status(&anyhow::anyhow!("the disk is full")), 1);
    Ok(())
}
