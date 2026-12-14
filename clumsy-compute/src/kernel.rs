//! Bare kernel identity, shared by kernel families.

// Family-specific signature/layout checks remain in the caller. This descriptor
// owns no tensor arguments, CUDA module, launch policy or runtime function handle.
macro_rules! descriptor {
    ($($host:tt)*) => {
        /// Export identity shared by host and device builds. The CPU pointer is erased
        /// for storage only; restore its original signature before invocation.
        /// Send/Sync describe this code handle, not its future memory arguments.
        #[derive(Clone, Copy)]
        pub struct Kernel { name: &'static str, $($host)* }
    };
}
cfg_if::cfg_if! {
    if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] { descriptor!(cpu: unsafe extern "C" fn(),); }
    else { descriptor!(); }
}
impl Kernel {
    #[inline]
    pub const fn name(&self) -> &'static str {
        self.name
    }
    cfg_if::cfg_if! {
        if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
            /// Store a code address, without certifying any callable signature.
            #[inline]
            pub const fn new(name: &'static str, cpu: unsafe extern "C" fn()) -> Self { Self { name, cpu } }
            /// Erased code address, NOT a zero-argument invocation interface.
            /// Restore the original complete signature/ABI before calling it.
            /// <https://doc.rust-lang.org/std/primitive.fn.html#abi-compatibility>
            #[inline]
            pub const fn cpu(&self) -> unsafe extern "C" fn() { self.cpu }
        } else {
            /// Device descriptors have no host code address in device compilation.
            #[inline]
            pub const fn new(name: &'static str) -> Self { Self { name } }
        }
    }
}

/// One aggregate parameter, never a byte serialization (which could read padding).
/// Keep the argument unmoved until launch returns. This does not certify its ABI.
#[inline]
pub fn kernel_params<A>(args: &A) -> [*mut core::ffi::c_void; 1] {
    [core::ptr::from_ref(args).cast_mut().cast()]
}

/// The typed kernel selected by an argument packet and an optional operation role.
///
/// `#[kernel(entry = Role)]` supplies the implementation from the entry's actual
/// signature. Use `()` when a packet has one operation. Role tags distinguish
/// operations that share a packet without adding a field to its native ABI.
/// `W` contains prepared host facts and defaults to `()` just as on `TypedKernel`.
/// This association does not relax the entry's unsafe memory or numerical contract.
pub trait Entry<Role = (), W = ()>: Sized {
    const KERNEL: TypedKernel<Self, W>;
}

#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
mod abi {
    use core::alloc::Layout;

    /// Host expectation for one explicit device parameter, relative to the start of the parameter block.
    #[derive(Clone, Copy)]
    pub struct ParamAbi {
        pub offset: usize,
        pub layout: Layout,
        rust_name: fn() -> &'static str,
    }
    impl ParamAbi {
        /// A by-value parameter stored at `offset` in the host argument record.
        pub const fn at<T>(offset: usize) -> Self {
            Self {
                offset,
                layout: Layout::new::<T>(),
                rust_name: core::any::type_name::<T>,
            }
        }
        /// For diagnostics only; the Rust type name is neither a stable ID nor a GPU symbol.
        pub fn type_name(&self) -> &'static str {
            (self.rust_name)()
        }
    }
    /// The by-value argument block used by the catalogue and its ordered explicit parameters.
    #[derive(Clone, Copy)]
    pub struct KernelAbi {
        pub layout: Layout,
        pub params: &'static [ParamAbi],
    }
    impl KernelAbi {
        /// Argument block and parameters for a by-value `unsafe extern "C" fn(A)`.
        pub const fn of<A>() -> Self {
            Self {
                layout: Layout::new::<A>(),
                params: <unsafe extern "C" fn(A)>::PARAMS,
            }
        }
    }
    mod sealed {
        pub trait Sealed {}
        impl<A> Sealed for unsafe extern "C" fn(A) {}
    }
    /// Signature of a normal by-value aggregate entry, regardless of how many fields
    /// it contains. External CUDA field lists are described explicitly on `TypedKernel`.
    /// ```
    /// use clumsy_compute::KernelSignature;
    /// #[repr(C)]
    /// struct Args { address: u64, len: u32 }
    /// type Entry = unsafe extern "C" fn(Args);
    /// let [param] = Entry::PARAMS else { panic!("one aggregate") };
    /// assert_eq!(param.type_name(), core::any::type_name::<Args>());
    /// assert_eq!((param.offset, param.layout), (0, core::alloc::Layout::new::<Args>()));
    /// ```
    pub trait KernelSignature: sealed::Sealed {
        const PARAMS: &'static [ParamAbi];
    }
    impl<A> KernelSignature for unsafe extern "C" fn(A) {
        const PARAMS: &'static [ParamAbi] = &[ParamAbi::at::<A>(0)];
    }
}
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub use abi::{
    KernelAbi,
    KernelSignature,
    ParamAbi,
};

/// Host-side policy wired to a concrete entry by the kernel attribute. W contains
/// prepared host facts when the device argument has external metadata pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub type LaunchPolicy<A, W> = fn(&A, &W, &crate::launch::LaunchContext<'_>) -> crate::launch::PlanResult;
/// Host-side metadata predicate wired to a concrete entry by the kernel
/// attribute's `admit` option. It checks a packet without reading its
/// pointees and returns the packet's logical work; zero means nothing to run.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub type Admission<A> = fn(&A) -> Result<u64, crate::launch::LaunchError>;
type Invariant<T> = core::marker::PhantomData<fn(T) -> T>;

/// Shared typed descriptor for every kernel family. A and W are invariant; the
/// descriptor owns neither arguments nor memory. Only the attribute or an unsafe
/// constructor may pair a bare code address with an argument signature.
///
/// ```
/// use clumsy_compute::{launch::{LaunchContext, LaunchPlan, PlanResult}, memory::{Global, ReadWrite}};
/// #[repr(C)]
/// struct Args { output: Global<u32, ReadWrite>, len: u64, value: u32 }
/// fn plan(args: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
///     LaunchPlan::linear(args.len, 256, 4, context)
/// }
/// #[clumsy_compute::kernel(launch = plan)]
/// unsafe fn example_fill(args: Args) {
///     unsafe { clumsy_compute::data::fill(args.value, &args.output, args.len as usize); }
/// }
/// fn main() {
/// let mut values = [0u32;17];
/// let args = Args { output: Global::from(&mut values), len: 17, value: 7 };
/// assert_eq!(example_fill::TYPED.parameter_size(), size_of::<Args>());
/// let params = example_fill::TYPED.abi().params;
/// assert_eq!(params.len(), clumsy_compute::kernel_params(&args).len());
/// assert_eq!(params[0].type_name(), core::any::type_name::<Args>());
/// unsafe { example_fill::TYPED.dispatch(args); } // CPU never invokes the GPU policy.
/// assert_eq!(values, [7;17]);
/// }
/// ```
/// ```compile_fail
/// #[clumsy_compute::kernel]
/// unsafe fn expects_u32(_: u32) {}
/// fn main() {
/// unsafe { expects_u32::TYPED.dispatch(0u64); } // Exact argument type, not just equal size.
/// }
/// ```
/// ```compile_fail
/// #[clumsy_compute::kernel]
/// unsafe fn no_work(_: u32) {}
/// fn main() {
/// let _: clumsy_compute::TypedKernel<u32, u64> = no_work::TYPED; // Work defaults to ().
/// }
/// ```
/// ```compile_fail
/// #[clumsy_compute::kernel]
/// unsafe fn original(_: u32) {}
/// fn main() {
/// let _ = clumsy_compute::TypedKernel::<u64>::from_raw(original::KERNEL, None);
/// }
/// ```
pub struct TypedKernel<A, W = ()> {
    code: Kernel,
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    policy: Option<LaunchPolicy<A, W>>,
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    params: &'static [ParamAbi],
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    admission: Option<Admission<A>>,
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    shader: Option<crate::shader_arg::ShaderForm<A>>,
    signature: Invariant<(A, W)>,
}
impl<A, W> Copy for TypedKernel<A, W> {}
impl<A, W> Clone for TypedKernel<A, W> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<A, W> TypedKernel<A, W> {
    pub const fn name(&self) -> &'static str {
        self.code.name()
    }
    pub const fn parameter_size(&self) -> usize {
        size_of::<A>()
    }
    pub const fn parameter_align(&self) -> usize {
        align_of::<A>()
    }
    /// Expected native signature; `W` is host-only launch policy input, not a parameter.
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    pub const fn abi(&self) -> KernelAbi {
        KernelAbi {
            layout: core::alloc::Layout::new::<A>(),
            params: self.params,
        }
    }
    pub const fn code(&self) -> Kernel {
        self.code
    }
    cfg_if::cfg_if! {
        if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
            /// # Safety
            /// Code must have exactly unsafe extern "C" fn(A) on the host and
            /// the corresponding single-aggregate device ABI. A policy result
            /// that passes hardware validation must also preserve the entry's
            /// work, participation and scratch contracts.
            pub const unsafe fn from_raw(code: Kernel, policy: Option<LaunchPolicy<A, W>>) -> Self {
                Self { code, policy, params: KernelAbi::of::<A>().params, admission: None, shader: None, signature: core::marker::PhantomData }
            }
            /// Name the entry's metadata predicate. A launcher that cannot run
            /// the launch policy, because its device is not a native driver's,
            /// sizes the launch from the work this returns.
            pub const fn with_admission(mut self, admission: Option<Admission<A>>) -> Self {
                self.admission = admission;
                self
            }
            pub const fn admission(&self) -> Option<Admission<A>> {
                self.admission
            }
            /// Name the packet's shader argument form, which lets a launcher
            /// hand the packet to a device that takes bytes and bindings.
            pub const fn with_shader_form(mut self, shader: Option<crate::shader_arg::ShaderForm<A>>) -> Self {
                self.shader = shader;
                self
            }
            pub const fn shader_form(&self) -> Option<crate::shader_arg::ShaderForm<A>> {
                self.shader
            }
            /// Describe a nonempty list of CUDA parameters backed by values in `A`.
            /// Ordinary single-aggregate kernels can use `from_raw`.
            /// # Safety
            /// The CPU adapter must implement the same operation on host arguments. Each parameter must describe
            /// an initialized field of its exact type at its actual offset in `A`, in device
            /// declaration order. The launch policy and pointee contracts are as for `from_raw`.
            pub const unsafe fn from_cuda_parameters(name: &'static str, cpu: unsafe extern "C" fn(A), policy: LaunchPolicy<A, W>, params: &'static [ParamAbi]) -> Self {
                assert!(!params.is_empty());
                let mut end = 0;
                let mut i = 0;
                while i < params.len() {
                    let p = &params[i];
                    assert!(p.offset >= end && p.offset <= size_of::<A>() && p.layout.size() > 0);
                    assert!(p.layout.align() <= align_of::<A>() && p.offset.is_multiple_of(p.layout.align()));
                    assert!(p.layout.size() <= size_of::<A>() - p.offset);
                    end = p.offset + p.layout.size();
                    i += 1;
                }
                let code = Kernel::new(name, unsafe { core::mem::transmute::<unsafe extern "C" fn(A), unsafe extern "C" fn()>(cpu) });
                Self { code, policy: Some(policy), params, admission: None, shader: None, signature: core::marker::PhantomData }
            }
            /// Metadata-only planning. The policy must never dereference device
            /// pointers. W is the place for owned/borrowed prepared host facts.
            /// Hardware limits are checked even for custom policy results.
            pub fn plan(&self, args: &A, work: &W, context: &crate::launch::LaunchContext<'_>) -> crate::launch::PlanResult {
                let decision = self.policy.ok_or(crate::launch::LaunchError::MissingPolicy)?(args, work, context)?;
                if let crate::launch::LaunchDecision::Run(plan) = &decision {
                    if plan.work_items == 0 {
                        return Err(crate::launch::LaunchError::InvalidWork("a run needs nonzero work"));
                    }
                    context.validate(&plan.config)?;
                }
                Ok(decision)
            }
            /// Invoke the generated CPU entry, not its GPU policy. An entry whose
            /// work is divided by a share-aware traversal maps the calling
            /// thread's share, which is the whole domain unless a launcher set
            /// one; every other entry maps its whole domain in each call. See
            /// [`with_share`](crate::execution::with_share) for which traversals
            /// divide. C ABI panics abort.
            /// # Safety
            /// A's pointees satisfy the entry's CPU lifetime, extent, alignment
            /// and access contract. No device pointers may be dereferenced here.
            pub unsafe fn dispatch(&self, args: A) {
                let entry = core::mem::transmute::<unsafe extern "C" fn(), unsafe extern "C" fn(A)>(self.code.cpu());
                entry(args);
            }
        } else {
            /// # Safety
            /// Code must name the device entry with the exact by-value A ABI.
            pub const unsafe fn from_raw(code: Kernel) -> Self {
                Self { code, signature: core::marker::PhantomData }
            }
        }
    }
}
