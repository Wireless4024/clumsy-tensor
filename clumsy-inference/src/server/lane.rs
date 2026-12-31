//! One numerical job at a time per endpoint, including setup and cleanup.
use super::*;

mod execution;
#[cfg(feature = "image-io")]
pub(super) use execution::DeviceWork;
pub(super) use execution::Queued;
#[cfg(feature = "audio-io")]
pub(super) use execution::Reply;

pub(super) trait Configuration: Sized {
    type Extra: Default;
    const PREFIX: &'static str;
    const BUSY: &'static str;
    const NOT_FOUND: &'static str;
    const NOT_CONFIGURED: (&'static str, &'static str);
    const CANCEL_LIMIT: usize = BODY_LIMIT;
    const DETAILED_STATUS: bool = true;
    fn reset_progress(_: &Self::Extra) -> bool {
        Self::DETAILED_STATUS
    }

    fn model(&self) -> &str;
    fn settings(&self) -> &impl Serialize;
    fn references_storage(&self, storage: &Path) -> Result<bool>;
    fn capabilities(&self) -> Value {
        Value::Null
    }
    fn extend_status(_: &Manager<Self>, _: &mut Value) {}
    fn reset(_: &Self::Extra) {}
    fn retiring(_: &Self::Extra) -> bool {
        false
    }
    async fn shutdown(_: &Manager<Self>) {}
}

/// The controller can inspect every lane without knowing its configuration type.
pub(super) trait Managed {
    fn busy(&self) -> bool;
    fn status(&self) -> Value;
    fn model_entry(&self) -> Option<Value>;
    fn references_storage(&self, storage: &Path) -> Result<bool>;
}

#[derive(Default)]
pub(super) struct State {
    busy: Cell<bool>,
    changed: Notify,
    pub job: RefCell<Option<Value>>,
    pub cancel: RefCell<Option<Rc<engine::Cancellation>>>,
    pub progress: RefCell<LoadProgress>,
    #[cfg(feature = "image-io")]
    pub observer: RefCell<Option<Progress>>,
}
#[cfg(feature = "image-io")]
pub(super) type Progress = Rc<dyn Fn(&str)>;

impl State {
    pub fn phase(&self, name: &str) {
        if let Some(job) = self.job.borrow_mut().as_mut() {
            job["phase"] = name.into();
        }
        #[cfg(feature = "image-io")]
        self.report(name);
    }
    #[cfg(feature = "image-io")]
    pub fn report(&self, message: &str) {
        let observer = self.observer.borrow().clone();
        if let Some(observer) = observer {
            observer(message);
        }
    }
}

/// The worker holds this and its FIFO permit through accepted reads and device drain.
pub(super) struct Operation(pub Rc<State>);
impl Operation {
    pub fn configuring(&self) -> (Rc<engine::Cancellation>, LoadProgress) {
        // A completed request ID must never address this metadata operation.
        self.0.job.borrow_mut().take();
        let cancel = Rc::new(engine::Cancellation::default());
        *self.0.cancel.borrow_mut() = Some(cancel.clone());
        let progress = LoadProgress::default();
        *self.0.progress.borrow_mut() = progress.clone();
        (cancel, progress)
    }
}
impl Drop for Operation {
    fn drop(&mut self) {
        self.0.cancel.borrow_mut().take();
        #[cfg(feature = "image-io")]
        self.0.observer.borrow_mut().take();
        self.0.busy.set(false);
        self.0.changed.notify_waiters();
    }
}

pub(super) struct Manager<C: Configuration> {
    pub configured: RefCell<Option<Rc<C>>>,
    pub state: Rc<State>,
    pub worker: RefCell<Option<clumsy_runtime::JoinHandle<()>>>,
    pub extra: C::Extra,
    closing: Cell<bool>,
}
impl<C: Configuration> Default for Manager<C> {
    fn default() -> Self {
        Self {
            configured: RefCell::default(),
            state: Rc::default(),
            worker: RefCell::default(),
            extra: C::Extra::default(),
            closing: Cell::default(),
        }
    }
}
impl<C: Configuration> Drop for Manager<C> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.get_mut() {
            worker.abort();
        }
    }
}
impl<C: Configuration> Managed for Manager<C> {
    fn busy(&self) -> bool {
        self.state.busy.get() || C::retiring(&self.extra)
    }
    fn status(&self) -> Value {
        let mut status = json!({"enabled":true,"busy":self.busy(),
            "configuration":self.configured.borrow().as_deref().map(C::settings),
            "job":*self.state.job.borrow()});
        if C::DETAILED_STATUS {
            status["load"] = json!(self.state.progress.borrow().snapshot());
            status["capabilities"] = self
                .configured
                .borrow()
                .as_ref()
                .map_or(Value::Null, |c| c.capabilities());
        }
        C::extend_status(self, &mut status);
        status
    }
    fn model_entry(&self) -> Option<Value> {
        let config = self.configured.borrow();
        let config = config.as_ref()?;
        let mut capabilities = config.capabilities();
        capabilities["chat"] = false.into();
        Some(json!({"id":config.model(),"object":"model","created":0,"owned_by":"local","capabilities":capabilities}))
    }
    fn references_storage(&self, storage: &Path) -> Result<bool> {
        self.configured
            .borrow()
            .as_ref()
            .map_or(Ok(false), |c| c.references_storage(storage))
    }
}
impl<C: Configuration> Manager<C> {
    pub fn replace_configuration(&self, configuration: Option<C>) {
        *self.configured.borrow_mut() = configuration.map(Rc::new);
        C::reset(&self.extra);
    }
    pub fn configuration(&self) -> Result<Rc<C>, ApiError> {
        self.configured.borrow().clone().ok_or_else(|| {
            let (code, message) = C::NOT_CONFIGURED;
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, code, message)
        })
    }
    pub fn begin(&self, controller: &Controller) -> Result<Operation, ApiError> {
        if controller.removing.get() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_removal_busy",
                "wait for owned model removal to finish",
            ));
        }
        if matches!(
            controller.state(),
            ControllerState::Stopping | ControllerState::Unloading | ControllerState::Model(ModelState::Cancelling)
        ) {
            return Err(transition());
        }
        self.begin_owned()
    }
    /// Tool children already own the parent's admission. They must still obey
    /// shutdown and exclusivity in the child lane.
    pub fn begin_owned(&self) -> Result<Operation, ApiError> {
        if self.closing.get() {
            return Err(transition());
        }
        if self.state.busy.replace(true) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                C::BUSY,
                "wait for the current operation and cleanup to finish",
            ));
        }
        Ok(Operation(self.state.clone()))
    }
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub fn begin_change(&self, controller: &Controller) -> Result<Operation, ApiError> {
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                C::BUSY,
                "wait for queued inference and cleanup before changing configuration",
            ));
        }
        self.begin(controller)
    }
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub fn clear(&self, controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        self.finish_clear(self.begin_change(controller)?)
    }
    pub fn finish_clear(&self, operation: Operation) -> Result<Response<ResponseBody>, ApiError> {
        self.replace_configuration(None);
        drop(operation);
        Ok(json_response(StatusCode::OK, self.status()))
    }
    pub async fn cancel(&self, request: Request<Incoming>, id: &str) -> Result<Response<ResponseBody>, ApiError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Empty {}
        let _: Empty = serde_json::from_slice(&body_limit(request, C::CANCEL_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let mut job = self.state.job.borrow_mut();
        let Some(job) = job.as_mut().filter(|job| job["id"].as_str() == Some(id)) else {
            return Err(ApiError::new(StatusCode::NOT_FOUND, C::NOT_FOUND, "request not found"));
        };
        if let Some(cancel) = self.state.cancel.borrow().as_ref() {
            job["state"] = "cancelling".into();
            cancel.cancel(ApiError::cancelled());
        }
        Ok(json_response(StatusCode::OK, job.clone()))
    }
    pub async fn shutdown(&self) {
        self.closing.set(true);
        if let Some(cancel) = self.state.cancel.borrow().as_ref() {
            cancel.cancel(ApiError::cancelled());
        }
        let worker = self.worker.borrow_mut().take();
        if let Some(worker) = worker {
            let _ = worker.await;
        }
        while self.state.busy.get() {
            self.state.changed.notified().await;
        }
        C::shutdown(self).await;
        self.replace_configuration(None);
    }
}
fn transition() -> ApiError {
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "model_transition",
        "wait for server shutdown or model cleanup to finish",
    )
}

#[test]
fn embedding_removal_is_a_conflict_not_a_server_transition() -> Result<()> {
    let (controller, _) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
    controller.removing.set(true);
    let error = controller.embeddings.begin(&controller).err().expect("removal guard");
    assert_eq!((error.status, error.code), (StatusCode::CONFLICT, "model_removal_busy"));
    assert!(!controller.embeddings.busy());
    assert!(controller.fifo.is_idle());
    Ok(())
}

#[cfg(not(all(feature = "audio-io", feature = "image-io")))]
#[derive(Default)]
pub(super) struct Disabled {}
#[cfg(not(all(feature = "audio-io", feature = "image-io")))]
impl Managed for Disabled {
    fn busy(&self) -> bool {
        false
    }
    fn status(&self) -> Value {
        json!({"enabled":false,"busy":false,"configuration":null,"job":null})
    }
    fn model_entry(&self) -> Option<Value> {
        None
    }
    fn references_storage(&self, _: &Path) -> Result<bool> {
        Ok(false)
    }
}
#[cfg(not(all(feature = "audio-io", feature = "image-io")))]
impl Disabled {
    pub async fn shutdown(&self) {}
}
#[cfg(not(all(feature = "audio-io", feature = "image-io")))]
pub(super) fn unavailable(code: &'static str, feature: &str) -> ApiError {
    ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        code,
        format!("this executable requires the {feature} feature"),
    )
}
