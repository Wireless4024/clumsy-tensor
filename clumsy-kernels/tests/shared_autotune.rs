//! The public tuning core can execute typed host operations without native backends.
#![cfg(feature = "autotune")]

use anyhow::Result;
use clumsy_kernels::{
    BackendKey,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        ModuleTuning,
        NoMeasurement,
        TuningCache,
        TuningNamespace,
        TuningOptions,
        execute_heuristic,
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    rc::Rc,
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct Pointwise(u8);

struct AddArgs {
    input: Rc<[i32]>,
    output: Rc<RefCell<Vec<i32>>>,
    add: i32,
    key_calls: Cell<usize>,
    forbid_key: bool,
}
impl AddArgs {
    fn new(input: &[i32], add: i32) -> Self {
        Self {
            input: Rc::from(input),
            output: Rc::new(RefCell::new(vec![i32::MIN; input.len()])),
            add,
            key_calls: Cell::new(0),
            forbid_key: false,
        }
    }
}

struct AddPrepared {
    input: Rc<[i32]>,
    output: Rc<RefCell<Vec<i32>>>,
    add: i32,
}

#[derive(Default)]
struct Cpu {
    reject: Option<u8>,
    forbid_candidates: bool,
    candidate_lists: Cell<usize>,
    heuristic_calls: usize,
    preparations: [usize; 4],
    runs: usize,
}

impl AutotunableImpl for Pointwise {
    const CACHE_FAMILY: &'static str = "host-pointwise-test-v1";
    type Key = usize;
    type Args = AddArgs;
    type Runtime<'a> = Cpu;
    type Prepared = AddPrepared;

    fn key(args: &AddArgs) -> usize {
        assert!(!args.forbid_key, "bypass constructed a tuning key");
        args.key_calls.set(args.key_calls.get() + 1);
        args.input.len()
    }
    fn candidates(runtime: &Cpu, _: &AddArgs, level: TuningLevel) -> Result<Vec<Self>> {
        assert!(!runtime.forbid_candidates, "bypass constructed a candidate list");
        runtime.candidate_lists.set(runtime.candidate_lists.get() + 1);
        Ok(if level >= TuningLevel::Parameters {
            vec![Self(8), Self(1)]
        } else {
            vec![Self(1), Self(4)]
        })
    }
    fn heuristic(runtime: &mut Cpu, args: &AddArgs) -> Result<(Self, AddPrepared)> {
        runtime.heuristic_calls += 1;
        for choice in [Self(1), Self(4)] {
            if let Some(prepared) = choice.prepare(runtime, args)? {
                return Ok((choice, prepared));
            }
        }
        anyhow::bail!("no eligible host heuristic")
    }
    fn prepare(&self, runtime: &mut Cpu, args: &AddArgs) -> Result<Option<AddPrepared>> {
        let slot = match self.0 {
            1 => 0,
            4 => 1,
            8 => 2,
            _ => 3,
        };
        runtime.preparations[slot] += 1;
        Ok((slot != 3 && runtime.reject != Some(self.0)).then(|| AddPrepared {
            input: args.input.clone(),
            output: args.output.clone(),
            add: args.add,
        }))
    }
    unsafe fn run(&self, runtime: &mut Cpu, prepared: &mut AddPrepared) -> Result<()> {
        let mut output = prepared.output.borrow_mut();
        assert_eq!(output.len(), prepared.input.len());
        for (input, output) in prepared
            .input
            .chunks(usize::from(self.0))
            .zip(output.chunks_mut(usize::from(self.0)))
        {
            for (&input, output) in input.iter().zip(output) {
                *output = input + prepared.add;
            }
        }
        runtime.runs += 1;
        Ok(())
    }
}

struct MockTimer {
    available: bool,
    tie: bool,
    fail: bool,
    batches: usize,
}
impl Default for MockTimer {
    fn default() -> Self {
        Self {
            available: true,
            tie: false,
            fail: false,
            batches: 0,
        }
    }
}
impl Measurement<Pointwise> for MockTimer {
    fn is_available(&mut self) -> Result<bool> {
        Ok(self.available)
    }
    unsafe fn measure(
        &mut self,
        runtime: &mut Cpu,
        choice: &Pointwise,
        prepared: &mut AddPrepared,
        repeats: usize,
    ) -> Result<f32> {
        assert!(self.available, "unavailable measurement was called");
        anyhow::ensure!(!self.fail, "mock timer failure");
        self.batches += 1;
        for _ in 0..repeats {
            // SAFETY: the scheduler prepared this candidate on this runtime;
            // each repetition overwrites the complete owned output.
            unsafe { choice.run(runtime, prepared)? };
        }
        Ok(if self.tie { 1.0 } else { 1.0 / f32::from(choice.0) })
    }
}

fn execute<M: Measurement<Pointwise>>(
    cache: &mut TuningCache<Pointwise>,
    runtime: &mut Cpu,
    args: &AddArgs,
    options: TuningOptions<'_, Pointwise>,
    measurement: &mut M,
) -> Result<Pointwise> {
    // SAFETY: fixture candidates use owned, in-bounds CPU inputs and an exclusive
    // output borrow. Every run restores the complete result without accumulation.
    unsafe { cache.execute(runtime, args, options, measurement) }
}

#[test]
fn unavailable_measurement_reuses_or_falls_back_without_claiming_search() -> Result<()> {
    let mut cache = TuningCache::<Pointwise>::default();
    let mut runtime = Cpu::default();
    let first = AddArgs::new(&[1, 2, 3, 4, 5, 6, 7, 8], 3);
    let mut timer = MockTimer {
        available: false,
        ..MockTimer::default()
    };
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &first,
            TuningOptions::new(TuningLevel::Parameters),
            &mut timer
        )?,
        Pointwise(1)
    );
    assert_eq!(timer.batches, 0);
    assert_eq!(cache.get(&8).unwrap().searched_level, TuningLevel::Heuristic);
    assert_eq!(first.output.borrow().as_slice(), [4, 5, 6, 7, 8, 9, 10, 11]);

    timer.available = true;
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &first,
            TuningOptions::new(TuningLevel::Plans),
            &mut timer
        )?,
        Pointwise(4)
    );
    assert!(timer.batches > 0);
    assert_eq!(cache.get(&8).unwrap().searched_level, TuningLevel::Plans);

    let second = AddArgs::new(&[-8, -7, -6, -5, -4, -3, -2, -1], 2);
    let before = runtime.runs;
    let candidate_lists = runtime.candidate_lists.get();
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &second,
            TuningOptions::new(TuningLevel::Parameters),
            &mut NoMeasurement
        )?,
        Pointwise(4)
    );
    assert_eq!(runtime.runs, before + 1);
    assert_eq!(runtime.candidate_lists.get(), candidate_lists);
    assert_eq!(cache.get(&8).unwrap().searched_level, TuningLevel::Plans);
    assert_eq!(second.output.borrow().as_slice(), [-6, -5, -4, -3, -2, -1, 0, 1]);
    assert_eq!(first.output.borrow().as_slice(), [4, 5, 6, 7, 8, 9, 10, 11]);

    runtime.reject = Some(4);
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &second,
            TuningOptions::new(TuningLevel::Parameters),
            &mut NoMeasurement
        )?,
        Pointwise(1)
    );
    assert_eq!(cache.get(&8).unwrap().searched_level, TuningLevel::Heuristic);
    assert_eq!(second.output.borrow().as_slice(), [-6, -5, -4, -3, -2, -1, 0, 1]);
    Ok(())
}

#[test]
fn hints_reorder_only_declared_candidates_and_keep_the_incumbent_first() -> Result<()> {
    let mut cache = TuningCache::<Pointwise>::default();
    let mut runtime = Cpu::default();
    let args = AddArgs::new(&[1, 3, 5, 7], 2);
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &args,
            TuningOptions {
                level: TuningLevel::Plans,
                hints: &[Pointwise(99), Pointwise(8), Pointwise(4)],
            },
            &mut NoMeasurement,
        )?,
        Pointwise(4)
    );
    assert_eq!(
        runtime.preparations[2..],
        [0, 0],
        "hints must not enroll undeclared choices"
    );
    assert_eq!(cache.get(&4).unwrap().searched_level, TuningLevel::Heuristic);
    let mut timer = MockTimer {
        tie: true,
        ..MockTimer::default()
    };
    assert_eq!(
        execute(
            &mut cache,
            &mut runtime,
            &args,
            TuningOptions {
                level: TuningLevel::Parameters,
                hints: &[Pointwise(8), Pointwise(1)],
            },
            &mut timer,
        )?,
        Pointwise(4),
        "the incumbent wins an upgrade tie even when omitted from the new candidate list"
    );
    assert_eq!(runtime.preparations[3], 0);
    assert_eq!(cache.get(&4).unwrap().searched_level, TuningLevel::Parameters);
    assert_eq!(args.output.borrow().as_slice(), [3, 5, 7, 9]);
    Ok(())
}

#[cfg(feature = "fastrace")]
fn tuning_counters() -> [u64; 10] {
    let counts = clumsy_kernels::profiling::discovery_counters();
    [
        counts.tuning_module_lookups,
        counts.tuning_family_lookups,
        counts.tuning_keys,
        counts.tuning_candidates,
        counts.tuning_fingerprints,
        counts.tuning_disk_setups,
        counts.tuning_disk_reads,
        counts.tuning_disk_writes,
        counts.tuning_timers,
        counts.tuning_measurements,
    ]
}

#[test]
fn bypass_uses_the_family_heuristic_without_tuning_setup() -> Result<()> {
    let mut args = AddArgs::new(&[2, 4, 6, 8], 5);
    args.forbid_key = true;
    let mut runtime = Cpu {
        reject: Some(1),
        forbid_candidates: true,
        ..Cpu::default()
    };
    #[cfg(feature = "fastrace")]
    let before = tuning_counters();
    for _ in 0..2 {
        // SAFETY: this family prepares owned CPU buffers and every repetition
        // overwrites all output elements, including after an ineligible choice.
        assert_eq!(
            unsafe { execute_heuristic::<Pointwise>(&mut runtime, &args)? },
            Pointwise(4)
        );
    }
    #[cfg(feature = "fastrace")]
    assert_eq!(tuning_counters(), before);
    assert_eq!(args.key_calls.get(), 0);
    assert_eq!(runtime.candidate_lists.get(), 0);
    assert_eq!(runtime.heuristic_calls, 2);
    assert_eq!(runtime.preparations, [2, 2, 0, 0]);
    assert_eq!(runtime.runs, 2);
    assert_eq!(args.output.borrow().as_slice(), [7, 9, 11, 13]);
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct Sum;
impl AutotunableImpl for Sum {
    const CACHE_FAMILY: &'static str = "host-sum-test-v1";
    type Key = usize;
    type Args = Vec<i32>;
    type Runtime<'a> = i32;
    type Prepared = Vec<i32>;

    fn key(args: &Self::Args) -> usize {
        args.len()
    }
    fn candidates(_: &i32, _: &Self::Args, _: TuningLevel) -> Result<Vec<Self>> {
        Ok(vec![Self])
    }
    fn heuristic(_: &mut i32, args: &Self::Args) -> Result<(Self, Vec<i32>)> {
        Ok((Self, args.clone()))
    }
    fn prepare(&self, _: &mut i32, args: &Self::Args) -> Result<Option<Vec<i32>>> {
        Ok(Some(args.clone()))
    }
    unsafe fn run(&self, output: &mut i32, values: &mut Vec<i32>) -> Result<()> {
        *output = values.iter().sum();
        Ok(())
    }
}

fn namespace() -> TuningNamespace {
    TuningNamespace::new(BackendKey::new("cpu-fixture"), "host-pointwise", b"cpu-v1", b"code-v1")
}

#[test]
fn namespaces_and_typed_families_remain_separate_and_thread_local() -> Result<()> {
    let module = ModuleTuning::for_namespace(namespace());
    let cache = module.cache::<Pointwise>();
    let same = ModuleTuning::for_namespace(namespace()).cache::<Pointwise>();
    assert!(Rc::ptr_eq(&cache, &same));
    let args = AddArgs::new(&[1, 2, 3, 4, 5, 6, 7, 8], 1);
    execute(
        &mut cache.borrow_mut(),
        &mut Cpu::default(),
        &args,
        TuningOptions::new(TuningLevel::Heuristic),
        &mut NoMeasurement,
    )?;
    assert_eq!(same.borrow().len(), 1);
    for distinct in [
        TuningNamespace::new(
            BackendKey::new("other-cpu-fixture"),
            "host-pointwise",
            b"cpu-v1",
            b"code-v1",
        ),
        TuningNamespace::new(
            BackendKey::new("cpu-fixture"),
            "host-pointwise-alias",
            b"cpu-v1",
            b"code-v1",
        ),
        TuningNamespace::new(BackendKey::new("cpu-fixture"), "host-pointwise", b"cpu-v2", b"code-v1"),
        TuningNamespace::new(BackendKey::new("cpu-fixture"), "host-pointwise", b"cpu-v1", b"code-v2"),
    ] {
        assert!(
            ModuleTuning::for_namespace(distinct)
                .cache::<Pointwise>()
                .borrow()
                .is_empty()
        );
    }

    let sums = module.cache::<Sum>();
    assert!(sums.borrow().is_empty());
    let mut output = 0;
    // SAFETY: Sum only reads its owned input vector and replaces the current
    // scalar output. It shares no prepared state with the pointwise family.
    unsafe {
        sums.borrow_mut().execute(
            &mut output,
            &vec![1, 2, 3, 4, 5, 6, 7, 8],
            TuningOptions::new(TuningLevel::Plans),
            &mut NoMeasurement,
        )?;
    }
    assert_eq!(output, 36);
    assert_eq!(sums.borrow().get(&8).unwrap().searched_level, TuningLevel::Heuristic);
    assert_eq!(cache.borrow().len(), 1);
    assert_eq!(args.output.borrow().as_slice(), [2, 3, 4, 5, 6, 7, 8, 9]);
    std::thread::spawn(|| {
        assert!(
            ModuleTuning::for_namespace(namespace())
                .cache::<Pointwise>()
                .borrow()
                .is_empty()
        );
    })
    .join()
    .unwrap();
    Ok(())
}

#[test]
fn measurement_failure_does_not_install_a_winner() {
    let mut cache = TuningCache::<Pointwise>::default();
    let mut timer = MockTimer {
        fail: true,
        ..MockTimer::default()
    };
    let error = execute(
        &mut cache,
        &mut Cpu::default(),
        &AddArgs::new(&[1, 2, 3, 4], 1),
        TuningOptions::new(TuningLevel::Plans),
        &mut timer,
    )
    .unwrap_err();
    assert!(error.to_string().contains("mock timer failure"));
    assert!(cache.is_empty());
}
