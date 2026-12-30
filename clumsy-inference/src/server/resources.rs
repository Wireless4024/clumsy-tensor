//! One detached plan and one cleanup-owned lease across a tool transaction.
use super::*;
use clumsy_nn::resource::{
    Arena,
    Bundle,
    Denied,
    MemoryPolicy,
    Phase,
};
use clumsy_tensor::memory::{
    AllocationMemory,
    MemoryDomain,
};
#[cfg(any(feature = "image-io", test))]
use output::ByteBudget;

impl ApiError {
    pub(super) fn is_memory_admission(&self) -> bool {
        self.code == "memory_admission_failed"
    }
    pub(super) fn execution(
        error: anyhow::Error,
        job: &RefCell<Option<Value>>,
        peer: Option<&Bundle>,
        remaining: MemoryPolicy,
    ) -> Self {
        if let Some(api) = error.downcast_ref::<Self>() {
            return api.clone();
        }
        if let Some(denied) = error.downcast_ref::<Denied>()
            && let Some(job) = job.borrow_mut().as_mut()
        {
            job["memory_admission"] = json!(denied.report);
        }
        if memory_pressure(&error) {
            Self::memory_admission(error, peer, remaining)
        } else {
            Self::internal(format!("{error:#}"))
        }
    }
    pub(super) fn memory_failure(message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "memory_admission_failed", message)
    }
    pub(super) fn memory_admission(error: anyhow::Error, peer: Option<&Bundle>, remaining: MemoryPolicy) -> Self {
        let mut response = Self::memory_failure(format!("{error:#}"));
        response.retry_after_eviction = peer.is_some_and(|bundle| bundle.can_relieve(&error, remaining));
        response
    }
}
pub(super) fn memory_pressure(error: &anyhow::Error) -> bool {
    error.is::<Denied>() || clumsy_tensor::memory::is_memory_pressure(error)
}

pub(super) enum HostPhase {
    /// Also covers initial loads: transports can queue before a model is ready.
    Request(u64),
    ImageTool,
    ResidentText,
    Checkpoint,
}
pub(super) struct RetainedHost {
    pub total: u64,
    /// Import must reserve the original transport and workspace bound separately
    /// from the artifacts, media and output rechecked after loading.
    pub workspace: u64,
}
impl Shared {
    pub(super) fn retained_host(&self, phase: HostPhase) -> Result<RetainedHost, ApiError> {
        let overflow = || ApiError::internal("retained host extent overflow");
        let ingress = || transport::retained_ingress_bytes(self.capacity);
        // check_resources adds output as its own live backing for both text phases.
        let (output, workspace) = match phase {
            HostPhase::Request(workspace) => (
                self.output_budget.managed_bytes(),
                ingress()?.checked_add(workspace).ok_or_else(overflow)?,
            ),
            HostPhase::ImageTool => (
                self.output_budget.managed_bytes(),
                image_generation::TOOL_WORKSPACE_BYTES,
            ),
            HostPhase::ResidentText => (0, ingress()?),
            HostPhase::Checkpoint => (0, 0),
        };
        let bytes = [
            self.artifacts.borrow().managed_bytes(),
            #[cfg(any(feature = "image-io", test))]
            self.media_budget.managed_bytes(),
            output,
            workspace,
        ];
        let total = bytes.into_iter().try_fold(0, u64::checked_add).ok_or_else(overflow)?;
        Ok(RetainedHost { total, workspace })
    }
}

pub(super) struct State {
    pub bundle: RefCell<Option<Bundle>>,
    pub policy: MemoryPolicy,
    host_budget: RefCell<Option<Bundle>>,
    #[cfg(test)]
    pub capacity: RefCell<Option<Rc<dyn Fn(MemoryDomain) -> Result<Option<AllocationMemory>>>>>,
}

impl State {
    pub fn new(policy: MemoryPolicy) -> Self {
        Self {
            bundle: RefCell::new(None),
            policy,
            host_budget: RefCell::new(None),
            #[cfg(test)]
            capacity: RefCell::new(None),
        }
    }
    #[cfg(test)]
    pub fn fixture() -> Self {
        Self {
            bundle: RefCell::new(Some(Bundle::default())),
            ..Self::new(MemoryPolicy::default())
        }
    }
}
pub(super) struct Prepared {
    bundle: Bundle,
    phases: Vec<Phase>,
    parent: Vec<usize>,
    retained: usize,
}
impl Prepared {
    pub fn check(
        &self,
        service: &Service,
        accounting: &RefCell<tools::Accounting>,
        parent_live: bool,
    ) -> Result<(), ApiError> {
        let mut live = vec![self.retained];
        if parent_live {
            live.extend(&self.parent);
        }
        service.check_resources(&self.bundle, &self.phases, &live, Some(accounting))
    }
}
fn host(bundle: &mut Bundle, name: &str, bytes: u64) -> Result<(usize, usize)> {
    let backing = bundle.backing(name, Arena::Host { pinned: false }, bytes);
    Ok((backing, bundle.component(name, [backing])?))
}
impl Service {
    /// Retained peers must fit the active text policy. Persistent decoder pages
    /// are already in the model plan; transient execution uses configured
    /// device headroom. Visual preparation has its own larger working set.
    pub(super) async fn admit_retained_text(
        &self,
        operation: &engine::Operation,
        visual: bool,
    ) -> Result<(), ApiError> {
        if self.embeddings.resident_device().is_none() {
            return Ok(());
        }
        let bundle = self.resources.bundle.borrow().clone();
        if visual || bundle.is_none() {
            return self
                .embeddings
                .evict(Some(operation.permit.clone()), "text_workspace")
                .await;
        }
        let mut bundle = bundle.unwrap();
        let mut live = bundle.all_backings().collect::<Vec<_>>();
        let retained = self.retained_host(HostPhase::ResidentText)?.total;
        let (backing, _) = host(&mut bundle, "retained_text_transport", retained).map_err(ApiError::internal)?;
        live.push(backing);
        let phases = [Phase::new("resident_text", bundle.all_components())];
        match self.check_resources(&bundle, &phases, &live, Some(&operation.accounting)) {
            Ok(()) => Ok(()),
            Err(error) if error.retry_after_eviction => {
                self.embeddings
                    .evict(Some(operation.permit.clone()), "text_memory_pressure")
                    .await?;
                self.check_resources(&bundle, &phases, &live, Some(&operation.accounting))
            }
            Err(error) => Err(error),
        }
    }
    pub(super) fn attach_host_cache(&self, generator: &AutoGenerator) -> Result<()> {
        let budget = generator.host_resources()?;
        *self.host_cache.borrow_mut() = Some(self.checkpoint_store().unwrap_or_else(|| generator.backing_store()));
        if self.copy_retirement.borrow().is_none() {
            *self.copy_retirement.borrow_mut() = Some(generator.transfer_retirement());
        }
        if let Some(bundle) = self.resources.bundle.borrow_mut().as_mut()
            && !bundle
                .components
                .iter()
                .any(|component| component.name.as_ref() == clumsy_transformer::decoder::HOST_COPY_COMPONENT)
        {
            bundle.append("", &budget)?;
        }
        *self.resources.host_budget.borrow_mut() = Some(budget);
        Ok(())
    }
    /// The numerical owner declares bounded retained RAM, registered staging
    /// and recurrent copy capacity. History export needs no device compaction.
    pub fn check_checkpoint_resources(&self, additional: &Bundle) -> Result<(), ApiError> {
        let mut bundle = self.resources.bundle.borrow().clone().unwrap_or_default();
        if !bundle
            .components
            .iter()
            .any(|component| component.name.as_ref() == clumsy_transformer::decoder::HOST_COPY_COMPONENT)
            && let Some(budget) = self.resources.host_budget.borrow().as_ref()
        {
            bundle.append("", budget).map_err(ApiError::internal)?;
        }
        let live = bundle.all_backings().collect::<Vec<_>>();
        bundle.append("", additional).map_err(ApiError::internal)?;
        let retained = self.retained_host(HostPhase::Checkpoint)?.total;
        host(&mut bundle, "retained_host", retained).map_err(ApiError::internal)?;
        let phase = Phase::new("save_text_state", bundle.all_components());
        self.check_resources(&bundle, &[phase], &live, None)
    }
    fn resource_capacity(&self, domain: MemoryDomain) -> Result<Option<AllocationMemory>> {
        #[cfg(test)]
        if let Some(provider) = self.resources.capacity.borrow().as_ref() {
            return provider(domain);
        }
        if let Some(device) = self.device.borrow().as_ref()
            && device.memory_domain() == domain
        {
            return device.allocation_memory();
        }
        if let Some(device) = self.embeddings.resident_device()
            && device.memory_domain() == domain
        {
            return device.allocation_memory();
        }
        // After completed teardown there is no old Device in the recipe. This
        // temporary owner queries the current pool and retains no numerical state.
        domain.native()?.open()?.allocation_memory()
    }
    pub(super) fn observe_admission(
        &self,
        report: clumsy_nn::resource::Report,
        accounting: Option<&RefCell<tools::Accounting>>,
    ) {
        let report = Rc::new(report);
        if let Some(accounting) = accounting {
            accounting.borrow_mut().memory_admissions.push(report.clone());
        }
        self.status.borrow_mut().memory_admission = Some(report);
        self.changed.notify_waiters();
    }
    fn check_resources(
        &self,
        bundle: &Bundle,
        phases: &[Phase],
        live: &[usize],
        accounting: Option<&RefCell<tools::Accounting>>,
    ) -> Result<(), ApiError> {
        let mut bundle = bundle.clone();
        let mut live = live.to_vec();
        let mut policy = self.resources.policy;
        let peer = self.embeddings.retained_peer();
        if let Some(peer) = &peer {
            policy = policy.combined(peer.policy);
            let first = bundle.backings.len();
            bundle
                .append("retained_embedding/", &peer.resources)
                .map_err(ApiError::internal)?;
            live.extend(first..bundle.backings.len());
        }
        let (output, _) = host(
            &mut bundle,
            "retained_speech_output",
            self.output_budget.managed_bytes(),
        )
        .map_err(ApiError::internal)?;
        live.push(output);
        let report = bundle
            .evaluate(phases, &live, policy, |domain| self.resource_capacity(domain))
            .map_err(ApiError::internal)?;
        let decision = report.require();
        self.observe_admission(report, accounting);
        decision.map_err(|error| {
            ApiError::memory_admission(error, peer.as_ref().map(|p| &p.resources), self.resources.policy)
        })
    }
    pub(super) fn claim_phase(&self, permit: &Rc<Admission>) -> Result<(), ApiError> {
        if permit.phase_lease.borrow().is_some() {
            return Ok(());
        }
        if self.phase_busy.replace(true) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "resource_busy",
                "another tool transaction owns memory admission; retry after it completes",
            ));
        }
        *permit.phase_lease.borrow_mut() = Some(self.phase_busy.clone());
        Ok(())
    }
    pub fn prepare_tool_resources(
        &self,
        operation: &engine::Operation,
        output_bytes: u64,
        workspace_bytes: u64,
    ) -> Result<Prepared, ApiError> {
        self.claim_phase(&operation.permit)?;
        operation.permit.phase_workspace.set(workspace_bytes);
        let mut bundle = self.resources.bundle.borrow().clone().ok_or_else(|| {
            ApiError::new(
                StatusCode::CONFLICT,
                "resource_plan_unavailable",
                "tool admission requires a fully resident component plan",
            )
        })?;
        let parent = bundle.all_backings().collect::<Vec<_>>();
        let parent_components = bundle.all_components().collect::<Vec<_>>();
        let (retained, artifacts) = host(
            &mut bundle,
            "committed_artifacts",
            self.artifacts.borrow().managed_bytes(),
        )
        .map_err(ApiError::internal)?;
        let (_, output) = host(&mut bundle, "tool_output", output_bytes).map_err(ApiError::internal)?;
        let (_, workspace) =
            host(&mut bundle, "artifact_serialization", workspace_bytes).map_err(ApiError::internal)?;
        let mut child = vec![artifacts, output, workspace];
        if operation.meta.tools.residency == residency::Policy::Resident {
            child.extend(&parent_components);
        }
        let mut returning = parent_components;
        returning.extend([artifacts, output, workspace]);
        let prepared = Prepared {
            bundle,
            phases: vec![
                // Image components perform their own allocator-aware admission
                // after text teardown; this phase covers retained host output.
                Phase::new(
                    if operation.meta.tools.image_enabled() {
                        "image_tool_output"
                    } else {
                        "text_artifact"
                    },
                    child,
                ),
                Phase::new("return_to_text", returning),
            ],
            parent,
            retained,
        };
        // Conservative before-release feasibility: live parent host allocations
        // remain charged. No speculative credit for a release not yet completed.
        prepared.check(self, &operation.accounting, true)?;
        Ok(prepared)
    }
    pub fn check_return_resources(
        &self,
        permit: &Admission,
        accounting: &RefCell<tools::Accounting>,
    ) -> Result<(), ApiError> {
        let mut bundle = self.resources.bundle.borrow().clone().ok_or_else(|| {
            ApiError::new(
                StatusCode::CONFLICT,
                "resource_plan_unavailable",
                "return model has no captured resource plan",
            )
        })?;
        let (retained, _) = host(
            &mut bundle,
            "committed_artifacts",
            self.artifacts.borrow().managed_bytes(),
        )
        .map_err(ApiError::internal)?;
        host(&mut bundle, "artifact_serialization", permit.phase_workspace.get()).map_err(ApiError::internal)?;
        let phases = [Phase::new("return_to_text", bundle.all_components())];
        self.check_resources(&bundle, &phases, &[retained], Some(accounting))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_speech_response_changes_host_admission_until_last_drop() -> Result<()> {
        let (mut service, _) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(63);
        let bundle = Bundle::default();
        let phases = [Phase::new("next_request", [])];
        service.check_resources(&bundle, &phases, &[], None)?;
        let bytes = service.output_budget.reserve(64)?.into_bytes(vec![0; 64])?;
        let clone = bytes.clone();
        drop(bytes);
        assert_eq!(
            service.check_resources(&bundle, &phases, &[], None).unwrap_err().code,
            "memory_admission_failed"
        );
        drop(clone);
        service.check_resources(&bundle, &phases, &[], None)?;
        Ok(())
    }
    #[cfg(feature = "cuda")]
    #[test]
    fn snapshot_admission_charges_the_declared_host_and_native_copy_envelope() -> Result<()> {
        for host_limited in [false, true] {
            let (mut service, _) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
            let device: DeviceSelector = "cuda".parse()?;
            let mut bundle = Bundle::default();
            let backing = bundle.backing("fixture", Arena::Device { device, pooled: false }, 0);
            bundle.component("fixture", [backing])?;
            let retained = bundle.reserve("kv/host", Arena::Host { pinned: false }, 64);
            let staging = bundle.reserve("kv/staging", Arena::Host { pinned: true }, 8);
            let copy = bundle.reserve("kv/recurrent", Arena::Device { device, pooled: false }, 16);
            bundle.component(
                clumsy_transformer::decoder::HOST_COPY_COMPONENT,
                [retained, staging, copy],
            )?;
            *service.resources.bundle.borrow_mut() = Some(bundle);
            if host_limited {
                Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(8);
            }
            *service.resources.capacity.borrow_mut() = Some(Rc::new(move |_| {
                Ok(Some(clumsy_tensor::memory::AllocationMemory {
                    device: clumsy_tensor::DeviceMemory {
                        free_bytes: if host_limited { 4096 } else { 8 },
                        total_bytes: 4096,
                    },
                    pool: None,
                }))
            }));
            // Declared capacity is still required when base backings are live;
            // it cannot claim credit for allocations that have not happened.
            let error = service.check_checkpoint_resources(&Bundle::default()).unwrap_err();
            assert_eq!(error.code, "memory_admission_failed");
        }
        Ok(())
    }
    #[test]
    fn serialized_phase_lease_follows_the_last_cleanup_owner() -> Result<()> {
        let (service, _) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        let first = service.admit()?;
        let second = service.admit()?;
        service.claim_phase(&first)?;
        service.claim_phase(&first)?;
        assert_eq!(service.claim_phase(&second).unwrap_err().code, "resource_busy");
        let cleanup = first.clone();
        drop(first);
        assert!(service.phase_busy.get());
        drop(cleanup);
        assert!(!service.phase_busy.get());
        service.claim_phase(&second)?;
        assert!(service.phase_busy.get());
        drop(second);
        assert!(!service.phase_busy.get());
        assert_eq!(service.accepted.get(), 0);
        Ok(())
    }
}
