//! One bounded history per acquisition kind. A download and a conversion can
//! run together; file removal excludes both, including superseded attempts.
use super::*;
use profiles::models::{
    JobPhase,
    Record,
    Registry,
};

const ACTIVE_LIMIT: usize = 1;
pub(super) const RETAINED_LIMIT: usize = 32;

pub(super) struct State<T> {
    pub phase: JobPhase,
    pub result: Option<T>,
    pub error: Option<Box<str>>,
}
impl<T> State<T> {
    pub fn running() -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            phase: JobPhase::Running,
            result: None,
            error: None,
        }))
    }

    /// Retain the worker result even if its durable publication failed.
    pub fn finish(
        &mut self,
        phase: JobPhase,
        result: Option<T>,
        error: Option<Box<str>>,
        saved: Result<()>,
        action: &str,
    ) {
        self.result = result;
        (self.phase, self.error) = match saved {
            Ok(()) => (phase, error),
            Err(failure) => (
                JobPhase::Failed,
                Some(format!("record {action} result: {failure:#}").into()),
            ),
        };
    }
}

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Download,
    Export,
}

pub(super) trait Payload {
    type Output;
    const KIND: Kind;
    fn model(&self) -> Option<&str>;
    fn snapshot(&self, id: &str, state: &State<Self::Output>, detailed: bool) -> Value;
    /// False when publication has already won cancellation.
    fn cancel(&self) -> bool;
}

pub(super) struct Attempt<P: Payload> {
    pub id: Rc<str>,
    pub payload: P,
    pub state: Rc<RefCell<State<P::Output>>>,
    worker: Cell<Option<clumsy_runtime::JoinHandle<()>>>,
}
impl<P: Payload> Attempt<P> {
    pub fn phase(&self) -> JobPhase {
        self.state.borrow().phase
    }
    pub fn snapshot(&self, detailed: bool) -> Value {
        self.payload.snapshot(&self.id, &self.state.borrow(), detailed)
    }
    fn cancel(&self) {
        if self.phase().active() && self.payload.cancel() {
            self.state.borrow_mut().phase = JobPhase::Cancelling;
        }
    }
}
impl<P: Payload> Drop for Attempt<P> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            match P::KIND {
                Kind::Download => worker.abort(),
                // The supervisor owns the conversion thread through join.
                Kind::Export => self.cancel(),
            }
        }
    }
}

pub(super) struct Table<P: Payload> {
    jobs: RefCell<VecDeque<Rc<Attempt<P>>>>,
    pub models: Rc<RefCell<Registry>>,
    pub changed: Rc<Notify>,
    removing: Rc<Cell<bool>>,
    closing: Cell<bool>,
}
impl<P: Payload> Table<P> {
    pub fn new(models: Rc<RefCell<Registry>>, removing: Rc<Cell<bool>>, changed: Rc<Notify>) -> Self {
        Self {
            jobs: RefCell::default(),
            models,
            removing,
            changed,
            closing: Cell::default(),
        }
    }
    pub fn active(&self) -> Option<Rc<Attempt<P>>> {
        // Admission requires the previous job to be settled, so only the
        // newest can own the slot, even if its alias has been rebound.
        self.jobs.borrow().back().filter(|job| job.phase().active()).cloned()
    }
    // Admission, registry reservation and insertion run synchronously on the serving thread.
    pub fn admit(&self) -> Result<(), ApiError> {
        let closing = self.closing.get();
        let removing = self.removing.get();
        if !closing && !removing && self.active().is_none() {
            return Ok(());
        }
        let (status, code, message) = match P::KIND {
            Kind::Export => (
                StatusCode::CONFLICT,
                "export_busy",
                "wait for the active export or file removal to finish",
            ),
            Kind::Download if closing => (StatusCode::SERVICE_UNAVAILABLE, "server_stopping", "server is stopping"),
            Kind::Download if removing => (
                StatusCode::CONFLICT,
                "model_removal_busy",
                "wait for owned model removal to finish before acquiring files",
            ),
            Kind::Download => (
                StatusCode::CONFLICT,
                "download_busy",
                "wait for the active download or cancel it",
            ),
        };
        Err(ApiError::new(status, code, message))
    }
    pub fn insert(
        &self,
        id: Rc<str>,
        payload: P,
        state: Rc<RefCell<State<P::Output>>>,
        worker: clumsy_runtime::JoinHandle<()>,
    ) -> Value {
        let mut jobs = self.jobs.borrow_mut();
        // Admission requires no active attempt, so the oldest is always settled.
        if jobs.len() == RETAINED_LIMIT {
            jobs.pop_front();
        }
        let job = Rc::new(Attempt {
            id,
            payload,
            state,
            worker: Cell::new(Some(worker)),
        });
        let snapshot = job.snapshot(false);
        jobs.push_back(job);
        self.changed.notify_waiters();
        snapshot
    }
    pub fn list(&self) -> Value {
        json!({"jobs":self.jobs.borrow().iter().map(|job|job.snapshot(false)).collect::<Vec<_>>(),
            "active_limit":ACTIVE_LIMIT,"retained_limit":RETAINED_LIMIT})
    }
    pub fn matching(&self, record: &Record) -> Option<Rc<Attempt<P>>> {
        let id = &record.acquisition.as_ref()?.id;
        self.jobs
            .borrow()
            .iter()
            .rev()
            .find(|job| job.id.as_ref() == id.as_ref() && job.payload.model() == Some(&record.id))
            .cloned()
    }
    pub fn find(&self, id: &str) -> Result<Rc<Attempt<P>>, ApiError> {
        self.jobs
            .borrow()
            .iter()
            .find(|job| job.id.as_ref() == id)
            .cloned()
            .ok_or_else(|| {
                let (code, message) = match P::KIND {
                    Kind::Download => (
                        "download_not_found",
                        "download attempt is unknown or no longer retained",
                    ),
                    Kind::Export => ("export_not_found", "export job was not found in retained history"),
                };
                ApiError::new(StatusCode::NOT_FOUND, code, message)
            })
    }
    pub fn get(&self, id: &str) -> Result<Value, ApiError> {
        Ok(self.find(id)?.snapshot(true))
    }
    pub fn cancel(&self, id: &str) -> Result<Value, ApiError> {
        let job = self.find(id)?;
        job.cancel();
        self.changed.notify_waiters();
        Ok(job.snapshot(false))
    }
    pub async fn shutdown(&self) {
        self.closing.set(true);
        let jobs = std::mem::take(&mut *self.jobs.borrow_mut());
        for job in &jobs {
            job.cancel();
        }
        for job in jobs {
            if let Some(worker) = job.worker.take() {
                let _ = worker.await;
            }
        }
    }
}
