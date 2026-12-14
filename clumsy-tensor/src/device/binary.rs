//! Retain typed binary tuning buckets in generated signature slots. Runtime
//! slots only accelerate owner-local lookup; disk identity stays family/key based.
use crate::Result;
use clumsy_kernels::autotune::{
    AutotunableImpl,
    ModuleTuning,
    TuningCache,
};
use std::{
    any::Any,
    cell::{
        OnceCell,
        RefCell,
    },
    rc::Rc,
};

type Slot = OnceCell<Box<dyn Any>>;
type Bucket<I> = Rc<RefCell<TuningCache<I>>>;

#[derive(Default)]
pub(super) struct BinaryTuning {
    slots: OnceCell<Box<[Slot]>>,
}

impl BinaryTuning {
    pub(super) fn cache<I: AutotunableImpl + 'static>(
        &self,
        index: usize,
        enroll: impl FnOnce() -> Result<ModuleTuning>,
    ) -> Result<&Bucket<I>>
    where
        I::Key: 'static,
    {
        // Called only after explicit bypass returns. All signatures share one
        // lazy owner allocation; a warm dispatch uses one index and type check.
        let slots = self.slots.get_or_init(|| {
            (0..clumsy_kernels::binary::BINARY_TUNING_SLOTS)
                .map(|_| OnceCell::new())
                .collect()
        });
        let slot = &slots[index];
        let erased = match slot.get() {
            Some(bucket) => bucket,
            None => {
                // Failed enrollment leaves this slot free for the next call.
                let bucket = enroll()?.cache::<I>();
                slot.get_or_init(|| Box::new(bucket))
            }
        };
        Ok(erased
            .downcast_ref()
            .expect("sealed binary signature slot must identify its typed tuning bucket"))
    }
}
