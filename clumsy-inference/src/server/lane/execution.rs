//! Only the worker can release an active turn. The transport owns cancellation,
//! not the worker, and may go away long before cleanup completes.
use super::*;

pub(in crate::server) struct Queued {
    pub permit: Rc<Admission>,
    text: Option<Rc<Service>>,
}
impl Queued {
    /// Capture the logical text instance and FIFO position before reading the body.
    pub fn admit(controller: &Controller) -> Result<Self, ApiError> {
        let permit = controller.admit_transport()?;
        permit.enqueue(controller)?;
        Ok(Self {
            permit,
            text: controller.pending_instance().ok(),
        })
    }
    pub async fn wait(&self, peer: &LocalSocket) -> Result<(), ApiError> {
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => Err(transport::peer_error(read)),
            ready = self.permit.wait_turn().fuse() => ready,
        }
    }
}

pub(in crate::server) struct Reply<T> {
    pub id: Rc<str>,
    pub cancel: Rc<engine::Cancellation>,
    pub result: oneshot::Receiver<Result<T, ApiError>>,
}
impl<T> Reply<T> {
    pub async fn wait(self, peer: LocalSocket) -> Result<T, ApiError> {
        let _owner = residency::CancelOnDrop(self.cancel);
        futures_util::select_biased! {
            result = self.result.fuse() => result.map_err(|_| ApiError::internal("numerical worker stopped"))?,
            read = peer.peer_read().fuse() => Err(transport::peer_error(read)),
        }
    }
}

pub(in crate::server) struct Execution {
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub id: Rc<str>,
    pub cancel: Rc<engine::Cancellation>,
    pub permit: Rc<Admission>,
    pub text: Option<Rc<Service>>,
    pub started: Instant,
    operation: Operation,
}
/// Split before spawning so a streaming response can wire its producer to the
/// same cancellation handle and terminal result as an ordinary HTTP response.
pub(in crate::server) struct Worker<'a, C: Configuration, T> {
    manager: &'a Manager<C>,
    operation: Operation,
    queued: Queued,
    id: Rc<str>,
    cancel: Rc<engine::Cancellation>,
    done: oneshot::Sender<Result<T, ApiError>>,
}
impl<C: Configuration> Manager<C> {
    pub fn request<T>(
        &self,
        controller: &Controller,
        operation: Operation,
        queued: Queued,
    ) -> (Worker<'_, C, T>, Reply<T>) {
        self.worker(operation, queued, controller.id(C::PREFIX), Rc::default())
    }
    #[cfg(feature = "image-io")]
    pub fn child<T>(
        &self,
        operation: Operation,
        permit: Rc<Admission>,
        id: String,
        cancel: Rc<engine::Cancellation>,
    ) -> (Worker<'_, C, T>, Reply<T>) {
        self.worker(operation, Queued { permit, text: None }, id, cancel)
    }
    fn worker<T>(
        &self,
        operation: Operation,
        queued: Queued,
        id: String,
        cancel: Rc<engine::Cancellation>,
    ) -> (Worker<'_, C, T>, Reply<T>) {
        let id: Rc<str> = id.into();
        let (done, result) = oneshot::channel();
        let reply = Reply {
            id: id.clone(),
            cancel: cancel.clone(),
            result,
        };
        let worker = Worker {
            manager: self,
            operation,
            queued,
            id,
            cancel,
            done,
        };
        (worker, reply)
    }
}
impl<C: Configuration, T: 'static> Worker<'_, C, T> {
    pub fn run(self, mut job: Value, work: impl AsyncFnOnce(&Execution) -> Result<T, ApiError> + 'static) {
        let Self {
            manager,
            operation,
            queued,
            id,
            cancel,
            done,
        } = self;
        job["id"] = id.as_ref().into();
        job["state"] = "running".into();
        job["error"] = Value::Null;
        let state = &operation.0;
        if C::reset_progress(&manager.extra) {
            *state.progress.borrow_mut() = LoadProgress::default();
        }
        *state.job.borrow_mut() = Some(job);
        *state.cancel.borrow_mut() = Some(cancel.clone());
        state.phase("opening");
        let worker = clumsy_runtime::spawn(async move {
            let execution = Execution {
                #[cfg(any(feature = "audio-io", feature = "image-io"))]
                id,
                operation,
                cancel,
                permit: queued.permit,
                text: queued.text,
                started: Instant::now(),
            };
            let result = work(&execution).await;
            execution
                .state()
                .finish(&result, C::DETAILED_STATUS.then_some(execution.started));
            drop(execution.operation);
            drop(execution.permit);
            let _ = done.send(result);
        });
        manager.worker.borrow_mut().replace(worker);
    }
}
impl State {
    pub fn finish<T>(&self, result: &Result<T, ApiError>, started: Option<Instant>) {
        if let Some(job) = self.job.borrow_mut().as_mut() {
            job["state"] = match result {
                Ok(_) => "succeeded",
                Err(error) if error.code == "request_cancelled" => "cancelled",
                Err(_) => "failed",
            }
            .into();
            if let Some(started) = started {
                job["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
            }
            job["error"] = result.as_ref().err().map(ApiError::value).unwrap_or(Value::Null);
        }
        self.phase("finished");
    }
}

impl Execution {
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub async fn cancelled(&self) -> ApiError {
        let error = self.cancel.wait().await;
        self.operation.cancelling();
        error
    }
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub async fn prepare<T>(
        &self,
        phase: &str,
        prepare: impl Future<Output = Result<T, ApiError>>,
    ) -> Result<T, ApiError> {
        self.state().phase(phase);
        futures_util::select_biased! {
            error = self.cancelled().fuse() => Err(error),
            result = prepare.fuse() => result,
        }
    }
    pub fn state(&self) -> &State {
        &self.operation.0
    }
    #[cfg(feature = "audio-io")]
    pub async fn audio<T>(
        &self,
        shared: &Shared,
        selector: DeviceSelector,
        retained: u64,
        work: impl AsyncFnOnce(Device, u64, LoadProgress) -> Result<T, ApiError>,
    ) -> Result<T, ApiError> {
        let prepare = residency::prepare_media(shared, self.text.as_ref(), &self.permit, &self.cancel);
        self.prepare("suspending_text", prepare).await?;
        let retained = retained
            .checked_add(self.text.as_ref().map_or(0, |text| text.host_cache_bytes()))
            .ok_or_else(|| ApiError::internal("retained checkpoint extent overflow"))?;
        let progress = self.state().progress.borrow().clone();
        let runtime = clumsy_runtime::Runtime::new().map_err(ApiError::internal)?;
        self.on_device(runtime, selector, DeviceWork::Audio, async |device| {
            work(device, retained, progress).await
        })
        .await
    }
    #[cfg(any(feature = "audio-io", feature = "image-io"))]
    pub async fn on_device<T>(
        &self,
        mut runtime: clumsy_runtime::Runtime,
        selector: DeviceSelector,
        kind: DeviceWork,
        work: impl AsyncFnOnce(Device) -> Result<T, ApiError>,
    ) -> Result<T, ApiError> {
        let device = selector.open_with_env_images().map_err(ApiError::internal)?;
        let result = self
            .operation
            .run(&mut runtime, &self.cancel, work(device.clone()))
            .await;
        #[cfg(feature = "audio-io")]
        if matches!(kind, DeviceWork::Audio) {
            self.state().phase("draining");
        }
        // Nested execution has drained accepted file reads. Fence the device
        // before publishing a voice, encoding a response or releasing admission.
        crate::drain(device).await.map_err(|error| match kind {
            #[cfg(feature = "image-io")]
            DeviceWork::ImageTool => ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "image_cleanup_failed",
                format!("image device cleanup failed: {error:#}"),
            ),
            _ => ApiError::internal(error),
        })?;
        result
    }
}
#[cfg(any(feature = "audio-io", feature = "image-io"))]
pub(in crate::server) enum DeviceWork {
    #[cfg(feature = "audio-io")]
    Audio,
    #[cfg(feature = "image-io")]
    Image,
    #[cfg(feature = "image-io")]
    ImageTool,
}
#[cfg(any(feature = "audio-io", feature = "image-io"))]
impl Operation {
    pub fn cancelling(&self) {
        if let Some(job) = self.0.job.borrow_mut().as_mut() {
            job["state"] = "cancelling".into();
        }
        #[cfg(feature = "image-io")]
        self.0.report("cancelling");
    }
    pub async fn run<T>(
        &self,
        runtime: &mut clumsy_runtime::Runtime,
        cancel: &engine::Cancellation,
        work: impl Future<Output = Result<T, ApiError>>,
    ) -> Result<T, ApiError> {
        let cancelled = cancel.wait().inspect(|_| self.cancelling());
        residency::run_request_work(runtime, cancelled, work).await
    }
}
