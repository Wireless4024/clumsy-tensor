//! Synthetic timing for interface tests; these values are not CPU measurements.
use super::{
    Bindings,
    Command,
    KEY,
};
use anyhow::Result;
use clumsy_kernels::{
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        ModuleTuning,
        TuningCache,
        TuningNamespace,
        TuningOptions,
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

pub(super) type Cache = Rc<RefCell<TuningCache<Columns>>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(super) struct Columns(u8);

impl AutotunableImpl for Columns {
    const CACHE_FAMILY: &'static str = "example-f32-matmul-columns-v1";
    type Key = [usize; 7];
    type Args = Bindings;
    type Runtime<'a> = ();
    type Prepared = Command;

    fn key(args: &Bindings) -> Self::Key {
        let [lhs, rhs, _] = &args.matrices;
        [
            args.m,
            args.n,
            args.k,
            lhs.strides[0],
            lhs.strides[1],
            rhs.strides[0],
            rhs.strides[1],
        ]
    }
    fn heuristic(_: &mut (), args: &Bindings) -> Result<(Self, Command)> {
        Ok((Self(1), Command::new(args.clone())?))
    }
    fn candidates(_: &(), _: &Bindings, level: TuningLevel) -> Result<Vec<Self>> {
        Ok(if level == TuningLevel::Heuristic {
            vec![Self(1)]
        } else {
            vec![Self(1), Self(4)]
        })
    }
    fn prepare(&self, _: &mut (), args: &Bindings) -> Result<Option<Command>> {
        if matches!(self.0, 1 | 4) {
            Ok(Some(Command::new(args.clone())?))
        } else {
            Ok(None)
        }
    }
    unsafe fn run(&self, _: &mut (), prepared: &mut Command) -> Result<()> {
        prepared.execute(usize::from(self.0));
        Ok(())
    }
}

struct MockMeasurement;
impl Measurement<Columns> for MockMeasurement {
    fn is_available(&mut self) -> Result<bool> {
        Ok(true)
    }
    unsafe fn measure(
        &mut self,
        runtime: &mut (),
        choice: &Columns,
        prepared: &mut Command,
        repeats: usize,
    ) -> Result<f32> {
        for _ in 0..repeats {
            // SAFETY: these are the concrete invocation and renewed grants
            // supplied to the shared scheduler; runs overwrite the full output.
            unsafe { choice.run(runtime, prepared)? };
        }
        Ok(1.0 / f32::from(choice.0))
    }
}

pub(super) fn cache() -> Cache {
    ModuleTuning::for_namespace(TuningNamespace::new(
        KEY,
        "semantic-matmul",
        b"local-cpu-byte-storage-v1",
        b"synthetic-f32-columns-v1",
    ))
    .cache::<Columns>()
}

pub(super) unsafe fn prepare(cache: &Cache, binding: &Bindings, level: TuningLevel) -> Result<(Columns, Command)> {
    // SAFETY: the backend caller retained the concrete resources and supplies
    // the same complete operation contract for every measured repetition.
    let choice = unsafe {
        cache
            .borrow_mut()
            .execute(&mut (), binding, TuningOptions::new(level), &mut MockMeasurement)?
    };
    let command = choice
        .prepare(&mut (), binding)?
        .ok_or_else(|| anyhow::anyhow!("selected mock choice became inapplicable"))?;
    Ok((choice, command))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Block,
        Buffer,
        Matrix,
    };
    use clumsy_compute::DType;
    use clumsy_kernels::backend::{
        BufferSpec,
        Format,
    };

    fn matrix(values: &[f32], strides: [usize; 2]) -> Matrix {
        let bytes: Vec<_> = values.iter().flat_map(|value| value.to_ne_bytes()).collect();
        let mut words = vec![Block { _bytes: [0; 16] }; bytes.len().div_ceil(16)];
        Buffer::bytes_mut(&mut words)[..bytes.len()].copy_from_slice(&bytes);
        Matrix {
            buffer: Rc::new(Buffer {
                spec: BufferSpec::new(Format::Dense(DType::F32), bytes.len(), 16).unwrap(),
                words: RefCell::new(words),
            }),
            origin: 0,
            strides,
        }
    }
    fn binding(lhs: &[f32; 2], rhs: &[f32; 2]) -> Bindings {
        Bindings {
            matrices: [matrix(lhs, [2, 1]), matrix(rhs, [1, 1]), matrix(&[0.], [1, 1])],
            m: 1,
            n: 1,
            k: 2,
        }
    }
    fn output(binding: &Bindings) -> f32 {
        let output = &binding.matrices[2];
        output.get(Buffer::bytes(&output.buffer.words.borrow()), 0, 0)
    }

    #[test]
    fn synthetic_measurement_selects_and_rebinds_a_typed_cached_choice() -> Result<()> {
        // A directly owned cache is isolated from optional disk-cache settings.
        let cache = Rc::new(RefCell::new(TuningCache::default()));
        let first = binding(&[1., 2.], &[3., 4.]);
        // SAFETY: these owned initialized matrices have disjoint output; every
        // candidate runs the complete synchronous operation with the same grants.
        let (choice, mut command) = unsafe { prepare(&cache, &first, TuningLevel::Plans)? };
        assert_eq!(choice, Columns(4), "synthetic timings favor the four-column preset");
        let record = *cache.borrow().get(&Columns::key(&first)).expect("measured record");
        assert_eq!(record.parameters, choice);
        assert_eq!(record.searched_level, TuningLevel::Plans);
        assert_eq!(output(&first), 11.);
        #[cfg(feature = "fastrace")]
        let prepared = clumsy_kernels::profiling::discovery_counters();
        // SAFETY: the same retained invocation and exclusive output are available.
        unsafe { choice.run(&mut (), &mut command)? };
        #[cfg(feature = "fastrace")]
        assert_eq!(clumsy_kernels::profiling::discovery_counters(), prepared);

        let second = binding(&[3., 4.], &[5., 6.]);
        #[cfg(feature = "fastrace")]
        let before_rebind = clumsy_kernels::profiling::discovery_counters();
        // SAFETY: second owns fresh buffers with the same validated shape/strides.
        let (reused, mut command) = unsafe { prepare(&cache, &second, TuningLevel::Plans)? };
        assert_eq!(reused, choice);
        assert_eq!(cache.borrow().len(), 1);
        #[cfg(feature = "fastrace")]
        {
            let after = clumsy_kernels::profiling::discovery_counters();
            assert_eq!(after.tuning_measurements, before_rebind.tuning_measurements);
            assert_eq!(after.tuning_candidates, before_rebind.tuning_candidates);
        }
        // SAFETY: this command retains the second invocation's fresh output.
        unsafe { reused.run(&mut (), &mut command)? };
        assert_eq!(output(&second), 39.);
        assert_eq!(
            output(&first),
            11.,
            "the cached choice retained no old invocation addresses"
        );
        Ok(())
    }
}
