//! Local immutable copies. Lookup hints never own numerical/device resources;
//! allocation charges follow strong consumers through index eviction and restore.
use super::CapacityError;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    EncodedHistory,
    EncodedParameters,
    Result,
    StoredBytes,
    StoredTensor,
    Tensor,
};
use std::{
    cell::{
        Cell,
        OnceCell,
        RefCell,
    },
    collections::HashMap,
    hash::{
        Hash,
        Hasher,
    },
    rc::{
        Rc,
        Weak,
    },
    task::{
        Poll,
        Waker,
    },
};
#[cfg(test)]
mod tests;

#[derive(Clone)]
pub(super) struct CopyKey {
    owner: Weak<()>,
    kind: u8,
    group: usize,
    start: usize,
    end: usize,
}
impl CopyKey {
    pub(super) fn history(owner: &Rc<()>, group: usize, start: usize, end: usize) -> Self {
        Self::new(owner, 0, group, start, end)
    }
    pub(super) fn parameters(owner: &Rc<()>, group: usize) -> Self {
        Self::new(owner, 1, group, 0, 0)
    }
    pub(super) fn recurrent(owner: &Rc<()>, end: usize) -> Self {
        Self::new(owner, 2, 0, 0, end)
    }
    pub(super) fn prepared(owner: &Rc<()>) -> Self {
        Self::new(owner, 3, 0, 0, 0)
    }
    fn new(owner: &Rc<()>, kind: u8, group: usize, start: usize, end: usize) -> Self {
        Self {
            owner: Rc::downgrade(owner),
            kind,
            group,
            start,
            end,
        }
    }
}
impl PartialEq for CopyKey {
    fn eq(&self, other: &Self) -> bool {
        self.owner.ptr_eq(&other.owner)
            && (self.kind, self.group, self.start, self.end) == (other.kind, other.group, other.start, other.end)
    }
}
impl Eq for CopyKey {}
impl Hash for CopyKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.owner.as_ptr().hash(state);
        (self.kind, self.group, self.start, self.end).hash(state);
    }
}

#[derive(Clone)]
pub(super) enum CopyValue {
    History(EncodedHistory),
    Parameters(EncodedParameters),
    Recurrent(Box<[Option<Box<[StoredTensor]>>]>),
    Prepared(crate::PreparedPrompt),
}
impl CopyValue {
    fn stored(&self) -> Vec<&StoredBytes> {
        match self {
            Self::History(value) => value.ranges().iter().map(|part| part.bytes()).collect(),
            Self::Parameters(value) => value.ranges().iter().map(|part| part.bytes()).collect(),
            Self::Recurrent(value) => value.iter().flatten().flatten().map(StoredTensor::bytes).collect(),
            Self::Prepared(_) => Vec::new(),
        }
    }
    fn tensors(&self) -> Vec<&Tensor> {
        if let Self::Prepared(value) = self {
            value.tensors().collect()
        } else {
            self.stored().into_iter().filter_map(StoredBytes::tensor).collect()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BackingStatus {
    Pending,
    Ready,
    Retryable,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct BackingUsage {
    pub capacity_bytes: u64,
    pub retained_bytes: u64,
    pub reserved_bytes: u64,
    pub peak_bytes: u64,
    pub objects: usize,
    pub hits: u64,
    pub joined: u64,
    pub misses: u64,
    pub evicted_bytes: u64,
    pub failures: u64,
}
impl BackingUsage {
    pub(super) fn occupied(&self) -> u64 {
        // Both charges draw on the same bounded budget.
        self.retained_bytes + self.reserved_bytes
    }
}
struct Budget {
    // Cells and charges must follow a join without retaining the store that owns them.
    parent: OnceCell<Rc<Budget>>,
    limit: Cell<u64>,
    retained: Cell<u64>,
    reserved: Cell<u64>,
    peak: Cell<u64>,
    failures: Cell<u64>,
}
impl Budget {
    fn root(self: &Rc<Self>) -> &Rc<Self> {
        let mut root = self;
        while let Some(parent) = root.parent.get() {
            root = parent;
        }
        root
    }
}
pub(super) struct AllocationCharge {
    budget: Rc<Budget>,
    bytes: u64,
}
impl Drop for AllocationCharge {
    fn drop(&mut self) {
        let budget = self.budget.root();
        budget.retained.set(budget.retained.get() - self.bytes);
    }
}
impl AllocationCharge {
    fn retain(self: &Rc<Self>, file: &clumsy_nn::FileBacking) {
        file.retain(self.clone());
        if let Some(record) = file.owner().downcast_ref::<super::disk::Record>() {
            record.charge(self.clone());
        }
    }
}
enum Value {
    Pending,
    Ready {
        value: CopyValue,
        charges: Vec<Rc<AllocationCharge>>,
    },
    Retryable(String),
}
struct Waiter(RefCell<Option<Waker>>);
struct CopyCell {
    value: RefCell<Value>,
    budget: Rc<Budget>,
    bytes: u64,
    age: Cell<u64>,
    waiters: RefCell<Vec<Weak<Waiter>>>,
}
impl CopyCell {
    fn status(&self) -> BackingStatus {
        match &*self.value.borrow() {
            Value::Pending => BackingStatus::Pending,
            Value::Ready { .. } => BackingStatus::Ready,
            Value::Retryable(_) => BackingStatus::Retryable,
        }
    }
    fn wake(&self) {
        let waiters = std::mem::take(&mut *self.waiters.borrow_mut());
        for waiter in waiters.into_iter().filter_map(|waiter| waiter.upgrade()) {
            let wake = waiter.0.borrow_mut().take();
            if let Some(wake) = wake {
                wake.wake();
            }
        }
    }
}
impl Drop for CopyCell {
    fn drop(&mut self) {
        if matches!(self.value.get_mut(), Value::Pending) {
            let budget = self.budget.root();
            budget.reserved.set(budget.reserved.get() - self.bytes);
        }
    }
}
#[derive(Clone)]
pub(super) struct CopyLease(Rc<CopyCell>);
impl CopyLease {
    pub(super) fn status(&self) -> BackingStatus {
        self.0.status()
    }
    pub(super) fn value(&self) -> Option<CopyValue> {
        match &*self.0.value.borrow() {
            Value::Ready { value, .. } => Some(value.clone()),
            _ => None,
        }
    }
    pub(super) async fn read(&self) -> Result<CopyValue> {
        let waiter = Rc::new(Waiter(RefCell::new(None)));
        let mut registered = false;
        std::future::poll_fn(|cx| {
            match &*self.0.value.borrow() {
                Value::Ready { value, .. } => return Poll::Ready(Ok(value.clone())),
                Value::Retryable(reason) => {
                    return Poll::Ready(Err(anyhow::anyhow!("host copy unavailable: {reason}")));
                }
                Value::Pending => (),
            }
            *waiter.0.borrow_mut() = Some(cx.waker().clone());
            if !registered {
                let mut waiters = self.0.waiters.borrow_mut();
                waiters.retain(|waiter| waiter.strong_count() != 0);
                waiters.push(Rc::downgrade(&waiter));
                registered = true;
            }
            Poll::Pending
        })
        .await
    }
}
pub(super) struct CopyWriter {
    lease: CopyLease,
    done: bool,
}
impl CopyWriter {
    pub(super) fn publish(self, value: CopyValue) -> Result<()> {
        Self::publish_batch(vec![(self, value)])
    }
    /// Several page objects may share the roots of one coalesced host run.
    /// Its full allocation remains charged until the last object consumer retires.
    pub(super) fn publish_batch(values: Vec<(Self, CopyValue)>) -> Result<()> {
        let Some((first, _)) = values.first() else {
            return Ok(());
        };
        let budget = first.lease.0.budget.root();
        let mut reserved = 0u64;
        for (writer, _) in &values {
            ensure!(
                Rc::ptr_eq(budget, writer.lease.0.budget.root())
                    && matches!(*writer.lease.0.value.borrow(), Value::Pending),
                "host copy publication owner mismatch"
            );
            reserved = reserved
                .checked_add(writer.lease.0.bytes)
                .context("host copy publication extent overflow")?;
        }
        let actual = StoredBytes::retained_bytes(values.iter().flat_map(|(_, value)| value.stored()))?
            .checked_add(clumsy_tensor::memory::retained_bytes(
                values
                    .iter()
                    .filter_map(|(_, value)| {
                        if let CopyValue::Prepared(value) = value {
                            Some(value.tensors())
                        } else {
                            None
                        }
                    })
                    .flatten(),
            )?)
            .context("backing allocation extent overflow")?;
        ensure!(
            values
                .iter()
                .flat_map(|(_, value)| value.tensors())
                .all(|tensor| matches!(tensor.device(), clumsy_nn::DeviceRef::Cpu)),
            "host copy contains device storage"
        );
        ensure!(actual == reserved, "host copy allocation differs from reservation");
        budget.reserved.set(budget.reserved.get() - reserved);
        budget.retained.set(budget.retained.get() + actual);
        let charge = Rc::new(AllocationCharge {
            budget: budget.clone(),
            bytes: actual,
        });
        let mut completed = Vec::new();
        for (mut writer, value) in values {
            for bytes in value.stored() {
                if let Some(file) = bytes.file_backing() {
                    charge.retain(file);
                }
            }
            *writer.lease.0.value.borrow_mut() = Value::Ready {
                value,
                charges: vec![charge.clone()],
            };
            writer.done = true;
            completed.push(writer.lease.clone());
        }
        for lease in completed {
            lease.0.wake();
        }
        Ok(())
    }
    pub(super) fn fail(mut self, reason: String) {
        self.finish_error(reason);
    }
    fn finish_error(&mut self, reason: String) {
        if self.done {
            return;
        }
        let cell = &self.lease.0;
        let budget = cell.budget.root();
        budget.reserved.set(budget.reserved.get() - cell.bytes);
        budget.failures.set(budget.failures.get() + 1);
        *cell.value.borrow_mut() = Value::Retryable(reason);
        self.done = true;
        cell.wake();
    }
}
impl Drop for CopyWriter {
    fn drop(&mut self) {
        self.finish_error("producer retired before publication".into());
    }
}
struct Store {
    parent: OnceCell<BackingStore>,
    budget: Rc<Budget>,
    index: RefCell<HashMap<CopyKey, Weak<CopyCell>>>,
    retained: RefCell<Vec<Rc<CopyCell>>>,
    clock: Cell<u64>,
    counters: Cell<BackingUsage>,
    cleaned_failures: Cell<u64>,
    disk: Option<super::disk::DiskBackend>,
    inputs: Option<BackingStore>,
}
/// Shared encoded CPU or managed-file backing. This owner may outlive the
/// numerical decoder; in-flight transfers retain their own completion owners.
#[derive(Clone)]
pub struct BackingStore(Rc<Store>);
impl BackingStore {
    pub async fn disk(config: super::DiskCacheConfig) -> Result<Self> {
        // Detaching a caller must not retire the directory or file reservations
        // while a blocking open/metadata operation still owns its descriptor.
        clumsy_runtime::spawn(async move {
            let mut store = Self::new(config.capacity_bytes);
            let inner = Rc::get_mut(&mut store.0).expect("new backing owner");
            inner.inputs = Some(Self::new(config.host_bytes));
            inner.disk = Some(super::disk::DiskBackend::open(config).await?);
            store.0.disk.as_ref().unwrap().load(&store).await?;
            Ok(store)
        })
        .await?
    }
    pub fn is_disk(&self) -> bool {
        self.disk_backend().is_some()
    }
    /// Retained CPU payload only; reusable I/O staging is charged separately by
    /// the decoder's resource declaration.
    pub fn host_usage(&self) -> BackingUsage {
        self.input_store().usage()
    }
    pub fn clear_unused_host(&self) {
        self.input_store().clear_unused();
    }
    pub fn disk_usage(&self) -> Option<BackingUsage> {
        let store = &self.root().0;
        store.disk.as_ref().map(|_| store.usage())
    }
    pub fn disk_status(&self) -> Option<serde_json::Value> {
        let store = &self.root().0;
        store.disk.as_ref().map(|disk| disk.status(store.usage()))
    }
    pub(super) fn observe_io(&self, queue: &clumsy_nn::TransferQueue) {
        if let Some(disk) = self.disk_backend() {
            disk.observe_io(queue);
        }
    }
    pub(super) fn disk_backend(&self) -> Option<&super::disk::DiskBackend> {
        self.root().0.disk.as_ref()
    }
    pub(super) fn input_store(&self) -> &Self {
        let root = self.root();
        root.0.inputs.as_ref().unwrap_or(root)
    }
    pub(super) fn lookup_disk(&self, tokens: &[clumsy_nn::U24]) -> Option<super::state::StateCheckpoint> {
        let root = self.root();
        root.0.disk.as_ref()?.lookup(tokens, root)
    }
    pub(super) fn charge_file(&self, file: &clumsy_nn::FileBacking) -> Result<()> {
        let store = &self.root().0;
        store.make_room(file.bytes())?;
        let budget = store.budget.clone();
        budget.retained.set(budget.retained.get() + file.bytes());
        budget
            .peak
            .set(budget.peak.get().max(budget.retained.get() + budget.reserved.get()));
        let charge = Rc::new(AllocationCharge {
            budget,
            bytes: file.bytes(),
        });
        charge.retain(file);
        Ok(())
    }
    pub(super) fn adopt(&self, value: CopyValue) -> Result<CopyLease> {
        let mut charges = Vec::new();
        let mut bytes = 0u64;
        for part in value.stored() {
            bytes = bytes
                .checked_add(part.len() as u64)
                .context("adopted object extent overflow")?;
            let charge = part
                .file_backing()
                .and_then(|file| file.retained::<AllocationCharge>())
                .context("adopted file has no physical reservation")?;
            if !charges.iter().any(|known| Rc::ptr_eq(known, &charge)) {
                charges.push(charge);
            }
        }
        Ok(self.root().0.insert(bytes, Value::Ready { value, charges }))
    }
    pub fn new(capacity_bytes: u64) -> Self {
        Self(Rc::new(Store {
            parent: OnceCell::new(),
            budget: Rc::new(Budget {
                parent: OnceCell::new(),
                limit: Cell::new(capacity_bytes),
                retained: Cell::new(0),
                reserved: Cell::new(0),
                peak: Cell::new(0),
                failures: Cell::new(0),
            }),
            index: RefCell::new(HashMap::new()),
            retained: RefCell::new(Vec::new()),
            clock: Cell::new(0),
            counters: Cell::new(BackingUsage::default()),
            cleaned_failures: Cell::new(0),
            disk: None,
            inputs: None,
        }))
    }
    pub fn usage(&self) -> BackingUsage {
        self.root().0.usage()
    }
    pub(super) fn budget(&self) -> super::CacheBudget {
        super::CacheBudget::Bytes(self.root().0.budget.limit.get())
    }
    pub fn clear_unused(&self) {
        let store = &self.root().0;
        if let Some(disk) = &store.disk {
            disk.clear_unused();
        }
        if let Some(inputs) = &store.inputs {
            inputs.clear_unused();
        }
        store
            .retained
            .borrow_mut()
            .retain(|cell| Rc::strong_count(cell) != 1 || cell.status() == BackingStatus::Pending);
        store.prune();
    }
    /// Bytes that cannot be reclaimed by releasing the supplied decoder-owned
    /// leases. External checkpoints and submitted producers retain their budget.
    pub(super) fn protected_bytes_except<'a>(&self, leases: impl IntoIterator<Item = &'a CopyLease>) -> u64 {
        let root = self.root();
        let mut known = HashMap::new();
        for lease in leases {
            *known.entry(Rc::as_ptr(&lease.0)).or_insert(0usize) += 1;
        }
        if let Some(disk) = &root.0.disk {
            disk.optional_leases(|lease| {
                *known.entry(Rc::as_ptr(&lease.0)).or_insert(0) += 1;
            });
        }
        let mut allocations = std::collections::HashSet::new();
        let mut bytes = root.0.budget.reserved.get();
        for cell in root.0.retained.borrow().iter() {
            if Rc::strong_count(cell) > 1 + known.get(&Rc::as_ptr(cell)).copied().unwrap_or(0)
                && let Value::Ready { charges, .. } = &*cell.value.borrow()
            {
                for charge in charges {
                    if allocations.insert(Rc::as_ptr(charge)) {
                        bytes = bytes.saturating_add(charge.bytes);
                    }
                }
            }
        }
        bytes
    }
    pub(super) fn file_overhang(leases: impl IntoIterator<Item = CopyLease>) -> u64 {
        let mut files: HashMap<usize, (u64, Vec<std::ops::Range<u64>>)> = HashMap::new();
        for lease in leases {
            if let Some(value) = lease.value() {
                for bytes in value.stored() {
                    if let StoredBytes::File { backing, offset, bytes } = bytes {
                        files
                            .entry(backing.identity() as usize)
                            .or_insert_with(|| (backing.bytes(), Vec::new()))
                            .1
                            .push(*offset..offset + *bytes as u64);
                    }
                }
            }
        }
        files.into_values().fold(0u64, |total, (bytes, mut ranges)| {
            ranges.sort_unstable_by_key(|range| range.start);
            let mut covered = 0;
            let mut end = 0;
            for range in ranges {
                covered += range.end.saturating_sub(end.max(range.start));
                end = end.max(range.end);
            }
            total.saturating_add(bytes.saturating_sub(covered))
        })
    }
    fn root(&self) -> &Self {
        let mut root = self;
        while let Some(parent) = root.0.parent.get() {
            root = parent;
        }
        root
    }
    pub(super) fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.root().0, &other.root().0)
    }
    /// Join existing CPU allocations without copying them or releasing their
    /// charges. Old handles and in-flight producers follow the same budget root.
    pub(super) fn merge(&self, other: &Self) -> Result<()> {
        let root = self.root();
        let other = other.root();
        if Rc::ptr_eq(&root.0, &other.0) {
            return Ok(());
        }
        ensure!(
            root.0.disk.is_none() && other.0.disk.is_none(),
            "disk checkpoint must retain its original managed store"
        );
        let capacity = root.0.budget.limit.get();
        let required = root.0.used().saturating_add(other.0.used());
        if required > capacity {
            // Do not evict reusable copies for a join that cannot fit even after eviction.
            let protected = root
                .protected_bytes_except([])
                .saturating_add(other.protected_bytes_except([]));
            if protected > capacity {
                return Err(CapacityError::BackingBudget {
                    required_bytes: protected,
                    capacity_bytes: capacity,
                }
                .into());
            }
            root.clear_unused();
            other.clear_unused();
        }
        let left = root.0.usage();
        let right = other.0.usage();
        let retained = left
            .retained_bytes
            .checked_add(right.retained_bytes)
            .context("joined host extent overflow")?;
        let reserved = left
            .reserved_bytes
            .checked_add(right.reserved_bytes)
            .context("joined host reservation overflow")?;
        let required = retained.checked_add(reserved).context("joined host extent overflow")?;
        if required > capacity {
            return Err(CapacityError::BackingBudget {
                required_bytes: required,
                capacity_bytes: capacity,
            }
            .into());
        }
        root.0.budget.retained.set(retained);
        root.0.budget.reserved.set(reserved);
        root.0
            .budget
            .peak
            .set(left.peak_bytes.max(right.peak_bytes).max(required));
        root.0.budget.failures.set(left.failures + right.failures);
        assert!(other.0.budget.parent.set(root.0.budget.clone()).is_ok());
        other.0.budget.retained.set(0);
        other.0.budget.reserved.set(0);
        root.0
            .retained
            .borrow_mut()
            .extend(std::mem::take(&mut *other.0.retained.borrow_mut()));
        root.0
            .index
            .borrow_mut()
            .extend(std::mem::take(&mut *other.0.index.borrow_mut()));
        let mut stats = root.0.counters.get();
        let added = other.0.counters.get();
        stats.hits += added.hits;
        stats.joined += added.joined;
        stats.misses += added.misses;
        stats.evicted_bytes += added.evicted_bytes;
        root.0.counters.set(stats);
        assert!(other.0.parent.set(root.clone()).is_ok());
        Ok(())
    }
    pub(super) fn set_capacity(&self, bytes: u64) -> Result<()> {
        let store = &self.root().0;
        let old = store.budget.limit.replace(bytes);
        if let Err(error) = store.make_room(0) {
            store.budget.limit.set(old);
            return Err(error);
        }
        Ok(())
    }
    pub(super) async fn prepared(
        &self,
        prompt: &crate::PreparedPrompt,
        queue: &clumsy_nn::TransferQueue,
    ) -> Result<(crate::PreparedPrompt, CopyLease)> {
        let owner = self.input_store();
        let bytes = prompt.checkpoint_bytes()?;
        let (lease, writer) = owner.request(CopyKey::prepared(prompt.backing_identity()), bytes)?;
        if let Some(writer) = writer {
            let permit = queue.reserve(bytes)?;
            let prompt = prompt.clone();
            let queue = queue.clone();
            permit
                .spawn(async move {
                    match prompt.copy_to_host(&queue).await {
                        Ok(value) => writer.publish(CopyValue::Prepared(value)),
                        Err(error) => {
                            writer.fail(error.to_string());
                            Err(error)
                        }
                    }
                })
                .await?
                .into_result()?;
        }
        let CopyValue::Prepared(value) = lease.read().await? else {
            anyhow::bail!("host input object type mismatch")
        };
        Ok((value, lease))
    }
    pub(super) fn lookup(&self, key: &CopyKey) -> Option<CopyLease> {
        self.root().0.lookup(key)
    }
    pub(super) fn missing_bytes(&self, key: &CopyKey, bytes: u64) -> Result<u64> {
        Ok(if self.root().0.available(key, bytes)?.is_some() {
            0
        } else {
            bytes
        })
    }
    pub(super) fn alias(&self, key: CopyKey, lease: &CopyLease) {
        self.root().0.alias(key, lease);
    }
    pub(super) fn request(&self, key: CopyKey, bytes: u64) -> Result<(CopyLease, Option<CopyWriter>)> {
        let store = &self.root().0;
        let failures = store.budget.failures.get();
        if store.cleaned_failures.replace(failures) != failures {
            store
                .retained
                .borrow_mut()
                .retain(|cell| cell.status() != BackingStatus::Retryable);
            store.prune();
        }
        let mut stats = store.counters.get();
        if let Some(lease) = store.available(&key, bytes)? {
            if lease.status() == BackingStatus::Pending {
                stats.joined += 1;
            } else {
                stats.hits += 1;
            }
            store.counters.set(stats);
            return Ok((lease, None));
        }
        store.make_room(bytes)?;
        let budget = &store.budget;
        budget.reserved.set(budget.reserved.get() + bytes);
        budget
            .peak
            .set(budget.peak.get().max(budget.retained.get() + budget.reserved.get()));
        let lease = store.insert(bytes, Value::Pending);
        store.alias(key, &lease);
        let mut stats = store.counters.get();
        stats.misses += 1;
        store.counters.set(stats);
        let writer = CopyWriter {
            lease: lease.clone(),
            done: false,
        };
        Ok((lease, Some(writer)))
    }
    pub(super) fn evict_one(&self) -> bool {
        self.root().0.evict_one()
    }
}

impl Store {
    fn used(&self) -> u64 {
        self.budget.retained.get() + self.budget.reserved.get()
    }
    fn usage(&self) -> BackingUsage {
        BackingUsage {
            capacity_bytes: self.budget.limit.get(),
            retained_bytes: self.budget.retained.get(),
            reserved_bytes: self.budget.reserved.get(),
            peak_bytes: self.budget.peak.get(),
            objects: self.retained.borrow().len(),
            failures: self.budget.failures.get(),
            ..self.counters.get()
        }
    }
    fn prune(&self) {
        self.index
            .borrow_mut()
            .retain(|key, value| key.owner.strong_count() != 0 && value.strong_count() != 0);
    }
    fn touch(&self, cell: &CopyCell) {
        let age = self.clock.get().saturating_add(1);
        self.clock.set(age);
        cell.age.set(age);
    }
    fn lookup(&self, key: &CopyKey) -> Option<CopyLease> {
        if key.owner.strong_count() == 0 {
            return None;
        }
        let cell = self.index.borrow().get(key)?.upgrade()?;
        self.touch(&cell);
        Some(CopyLease(cell))
    }
    fn available(&self, key: &CopyKey, bytes: u64) -> Result<Option<CopyLease>> {
        if let Some(lease) = self.lookup(key)
            && matches!(lease.status(), BackingStatus::Ready | BackingStatus::Pending)
        {
            ensure!(lease.0.bytes == bytes, "host copy identity has incompatible extent");
            return Ok(Some(lease));
        }
        Ok(None)
    }
    fn alias(&self, key: CopyKey, lease: &CopyLease) {
        self.index.borrow_mut().insert(key, Rc::downgrade(&lease.0));
        if self.index.borrow().len() > self.retained.borrow().len().saturating_mul(4) + 64 {
            self.prune();
        }
    }
    fn insert(&self, bytes: u64, value: Value) -> CopyLease {
        let cell = Rc::new(CopyCell {
            value: RefCell::new(value),
            budget: self.budget.clone(),
            bytes,
            age: Cell::new(0),
            waiters: RefCell::new(Vec::new()),
        });
        self.touch(&cell);
        // Empty recurrence inventories carry boundary metadata but no payload.
        // Keep them only for active consumers, never an unbounded zero-cost LRU.
        if bytes != 0 {
            self.retained.borrow_mut().push(cell.clone());
        }
        CopyLease(cell)
    }
    fn make_room(&self, bytes: u64) -> Result<()> {
        loop {
            let required = self.used().checked_add(bytes).context("host copy extent overflow")?;
            if required <= self.budget.limit.get() {
                return Ok(());
            }
            if !self.evict_one() {
                return Err(CapacityError::BackingBudget {
                    required_bytes: required,
                    capacity_bytes: self.budget.limit.get(),
                }
                .into());
            }
        }
    }
    fn evict_one(&self) -> bool {
        let mut retained = self.retained.borrow_mut();
        let victim = retained
            .iter()
            .enumerate()
            .filter(|(_, cell)| Rc::strong_count(cell) == 1 && cell.status() != BackingStatus::Pending)
            .min_by_key(|(_, cell)| cell.age.get())
            .map(|(i, _)| i);
        let Some(victim) = victim else {
            drop(retained);
            return self.disk.as_ref().is_some_and(super::disk::DiskBackend::evict_one);
        };
        let removed = retained.swap_remove(victim);
        let mut stats = self.counters.get();
        let before = self.budget.retained.get();
        drop(removed);
        stats.evicted_bytes += before - self.budget.retained.get();
        self.counters.set(stats);
        true
    }
}
