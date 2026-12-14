//! Per-thread observations for the example's contract checks, not backend state.
//! Reading these values does not initialize a provider or touch its registry.
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub factories: usize,
    pub initializations: usize,
    pub allocations: usize,
    pub writes: usize,
    pub reads: usize,
    pub module_loads: usize,
    pub preparations: usize,
    pub runs: usize,
    pub encoded_matmul_admissions: usize,
}

thread_local! {
    static COUNTS: Cell<Counts> = const { Cell::new(Counts {
        factories: 0,
        initializations: 0,
        allocations: 0,
        writes: 0,
        reads: 0,
        module_loads: 0,
        preparations: 0,
        runs: 0,
        encoded_matmul_admissions: 0,
    }) };
}

pub fn counts() -> Counts {
    COUNTS.with(Cell::get)
}

pub(crate) fn update(change: impl FnOnce(&mut Counts)) {
    COUNTS.with(|counts| {
        let mut value = counts.get();
        change(&mut value);
        counts.set(value);
    });
}
