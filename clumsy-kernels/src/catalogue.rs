//! Discover complete backend implementations without opening a device.
//! Factories must return the same logical names and backend keys on every thread
//! and must not query the catalogue while constructing it. Resolution validates
//! all roles before selecting winners, then freezes the inventory into indexed
//! rows. Runtime IDs stay on their originating thread and are never disk keys.
//!
//! The factory signature and explicit role are checked at compile time:
//! ```compile_fail
//! #[clumsy_kernels::module(default)]
//! fn wrong() -> u32 { 3 }
//! ```

use crate::{
    Module,
    ModuleSource,
    Variant,
};
use core::{
    cell::LazyCell,
    marker::PhantomData,
    num::NonZeroUsize,
};
use std::{
    boxed::Box,
    collections::{
        BTreeMap,
        BTreeSet,
    },
    rc::Rc,
    vec::Vec,
};

/// Identity of a backend implementation, shared by its provider and modules.
/// Names are exact keys: shader formats, devices and transports are not backend
/// identities. Independent implementations must use different keys even if they
/// accept the same artifact type. Constructing a key does not discover a device.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BackendKey(&'static str);

impl BackendKey {
    pub const CUDA: Self = Self::new(clumsy_compute::launch::Backend::Cuda.key());
    pub const HIP: Self = Self::new(clumsy_compute::launch::Backend::Hip.key());
    /// The separately linked WGPU provider, which runs a module's [`Shaders`](crate::Shaders).
    pub const WGPU: Self = Self::new("wgpu");

    pub const fn new(name: &'static str) -> Self {
        assert!(!name.is_empty(), "backend keys must not be empty");
        Self(name)
    }

    pub const fn name(self) -> &'static str {
        self.0
    }
}

impl From<clumsy_compute::launch::Backend> for BackendKey {
    fn from(backend: clumsy_compute::launch::Backend) -> Self {
        Self::new(backend.key())
    }
}

impl core::fmt::Display for BackendKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}

/// Precedence for every backend variant contributed by one factory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegistrationRole {
    Default,
    Override,
}

/// A factory contribution. The module must carry direct variants; registering
/// a catalogue reference would be recursive. A role applies independently to
/// each `(module name, backend key)` pair, never to the whole logical module.
pub struct Registration {
    role: RegistrationRole,
    module: Module,
}

impl Registration {
    pub fn new(role: RegistrationRole, module: Module) -> Self {
        Self { role, module }
    }
}

/// Linked factories, including builtins and `#[clumsy_kernels::module(...)]`.
/// Use [`with_catalogue`] for the frozen result, not linker iteration order.
#[cfg(not(target_arch = "wasm32"))]
#[linkme::distributed_slice]
pub static MODULES: [fn() -> Registration];

/// Built-in module factories. `wasm32` has no linker-based extension registry.
#[cfg(target_arch = "wasm32")]
pub use crate::builtin::registration::MODULES;

/// Index of a logical module in this thread's frozen catalogue.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ModuleId {
    index: usize,
    local: PhantomData<Rc<()>>,
}

impl ModuleId {
    fn new(index: usize) -> Self {
        Self {
            index,
            local: PhantomData,
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn index(self) -> usize {
        self.index
    }

    /// Revisit the logical descriptor without another name search.
    pub fn with<R>(self, visit: impl FnOnce(&Module) -> R) -> R {
        with_catalogue(|catalogue| visit(catalogue.module(self)))
    }
}

/// Index of a backend row in this thread's frozen catalogue.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct BackendId {
    index: usize,
    local: PhantomData<Rc<()>>,
}

impl BackendId {
    fn new(index: usize) -> Self {
        Self {
            index,
            local: PhantomData,
        }
    }
}

#[derive(Clone, Copy)]
struct VariantId(NonZeroUsize);

struct BackendRow {
    key: BackendKey,
    modules: Box<[Option<VariantId>]>,
}

/// Immutable logical names, backend rows and complete winning variants.
/// Maps exist only during construction. A retained backend/module pair selects
/// its variant through two checked slice indices and an optional compact index.
pub struct Catalogue {
    modules: Box<[Module]>,
    backends: Box<[BackendRow]>,
    variants: Box<[Variant]>,
}

impl Catalogue {
    /// Logical descriptors sorted by name, including empty builtin families.
    pub fn modules(&self) -> &[Module] {
        &self.modules
    }

    pub fn module(&self, id: ModuleId) -> &Module {
        &self.modules[id.index]
    }

    pub fn module_id(&self, name: &str) -> Option<ModuleId> {
        crate::profiling::module_looked_up();
        self.modules
            .binary_search_by(|module| module.name().cmp(name))
            .ok()
            .map(ModuleId::new)
    }

    /// Resolve a backend key once at owner construction or explicit discovery.
    pub fn backend(&self, key: BackendKey) -> Option<BackendId> {
        crate::profiling::backend_looked_up();
        self.backends
            .binary_search_by_key(&key, |row| row.key)
            .ok()
            .map(BackendId::new)
    }

    pub fn backend_key(&self, id: BackendId) -> BackendKey {
        self.backends[id.index].key
    }

    pub fn variant(&self, backend: BackendId, module: ModuleId) -> Option<&Variant> {
        let variant = self.backends[backend.index].modules[module.index]?;
        Some(&self.variants[variant.0.get() - 1])
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RegistrationError {
    Reference(&'static str),
    Duplicate {
        module: &'static str,
        backend: BackendKey,
        role: RegistrationRole,
    },
}

impl core::fmt::Display for RegistrationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Reference(name) => write!(f, "module registration {name} must provide direct variants"),
            Self::Duplicate { module, backend, role } => {
                write!(f, "duplicate {role:?} kernel module registration: {module}:{backend}")
            }
        }
    }
}

#[derive(Default)]
struct Candidates {
    default: Option<Variant>,
    replacement: Option<Variant>,
}

fn resolve(
    registrations: impl IntoIterator<Item = Registration>,
    builtins: &[&Module],
) -> Result<Catalogue, RegistrationError> {
    let mut names: BTreeSet<_> = builtins.iter().map(|module| module.name()).collect();
    let mut candidates: BTreeMap<(&'static str, BackendKey), Candidates> = BTreeMap::new();
    for Registration { role, module } in registrations {
        names.insert(module.name);
        let ModuleSource::Direct(variants) = module.source else {
            return Err(RegistrationError::Reference(module.name));
        };
        for variant in variants {
            let backend = variant.backend();
            let pair = candidates.entry((module.name, backend)).or_default();
            let slot = match role {
                RegistrationRole::Default => &mut pair.default,
                RegistrationRole::Override => &mut pair.replacement,
            };
            if slot.replace(variant).is_some() {
                return Err(RegistrationError::Duplicate {
                    module: module.name,
                    backend,
                    role,
                });
            }
        }
    }
    let modules: Box<[_]> = names.into_iter().map(Module::registered).collect();
    let mut rows: BTreeMap<BackendKey, Vec<Option<VariantId>>> = BTreeMap::new();
    let mut variants = Vec::new();
    for ((name, backend), pair) in candidates {
        let module = modules
            .binary_search_by(|module| module.name().cmp(name))
            .expect("collected module name");
        let row = rows.entry(backend).or_insert_with(|| std::vec![None; modules.len()]);
        row[module] = Some(VariantId(NonZeroUsize::new(variants.len() + 1).expect("variant index")));
        variants.push(pair.replacement.or(pair.default).expect("registered variant"));
    }
    Ok(Catalogue {
        modules,
        backends: rows
            .into_iter()
            .map(|(key, modules)| BackendRow {
                key,
                modules: modules.into_boxed_slice(),
            })
            .collect(),
        variants: variants.into_boxed_slice(),
    })
}

std::thread_local! {
    static CATALOGUE: LazyCell<Catalogue> = const { LazyCell::new(|| {
        resolve(MODULES.iter().map(|factory| factory()), crate::MODULES).unwrap_or_else(|error| panic!("{error}"))
    }) };
}

/// Visit the frozen catalogue. A backend override replaces its code and metadata
/// together; an omitted entry never falls through to the replaced variant.
pub fn with_catalogue<R>(visit: impl FnOnce(&Catalogue) -> R) -> R {
    crate::profiling::catalogue_visited();
    CATALOGUE.with(|catalogue| visit(catalogue))
}

pub fn with_module<R>(name: &str, visit: impl FnOnce(ModuleId, &Module) -> R) -> Option<R> {
    with_catalogue(|catalogue| {
        let id = catalogue.module_id(name)?;
        Some(visit(id, catalogue.module(id)))
    })
}

/// Resolve a descriptor for one backend. Direct descriptors bypass the named
/// catalogue. A logical ID is retained even when no backend variant exists,
/// allowing a native loader to check explicitly supplied images before reporting
/// missing code. Actual artifact, ABI and load errors do not select another variant.
///
/// # Panics
/// Panics if a catalogue descriptor's name is not registered in this thread's
/// catalogue. Direct descriptors do not require a registered name.
pub fn with_variant<R>(
    module: &Module,
    backend: BackendKey,
    visit: impl FnOnce(Option<ModuleId>, Option<&Variant>) -> R,
) -> R {
    match &module.source {
        ModuleSource::Direct(variants) => visit(None, variants.iter().find(|variant| variant.backend() == backend)),
        ModuleSource::Catalogue => with_catalogue(|catalogue| {
            let id = catalogue
                .module_id(module.name())
                .expect("registered name must exist on every thread");
            let variant = catalogue
                .backend(backend)
                .and_then(|backend| catalogue.variant(backend, id));
            visit(Some(id), variant)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WGPU: BackendKey = BackendKey::new("wgpu");
    struct Payload(u32);
    struct Entries(&'static [&'static str]);

    fn contribution(
        name: &'static str,
        backend: BackendKey,
        role: RegistrationRole,
        value: u32,
        entries: &'static [&'static str],
    ) -> Registration {
        Registration::new(
            role,
            Module::new(name).with_variant(
                Variant::new(backend)
                    .with_artifact(Payload(value))
                    .with_artifact(Entries(entries)),
            ),
        )
    }

    fn selected(catalogue: &Catalogue, name: &str, backend: BackendKey) -> (u32, &'static [&'static str]) {
        let variant = catalogue
            .variant(catalogue.backend(backend).unwrap(), catalogue.module_id(name).unwrap())
            .unwrap();
        (
            variant.get_artifact::<Payload>().unwrap().0,
            variant.get_artifact::<Entries>().unwrap().0,
        )
    }

    #[test]
    fn scoped_override_replaces_payload_and_metadata_without_entry_fallback() {
        let catalogue = resolve(
            [
                contribution("nn", BackendKey::CUDA, RegistrationRole::Default, 1, &["native_cuda"]),
                contribution("nn", WGPU, RegistrationRole::Override, 4, &["new"]),
                contribution("nn", BackendKey::HIP, RegistrationRole::Default, 2, &["native_hip"]),
                contribution("nn", WGPU, RegistrationRole::Default, 3, &["new", "omitted"]),
            ],
            &[],
        )
        .unwrap();
        assert_eq!(catalogue.modules().len(), 1);
        assert_eq!(selected(&catalogue, "nn", BackendKey::CUDA), (1, &["native_cuda"][..]));
        assert_eq!(selected(&catalogue, "nn", BackendKey::HIP), (2, &["native_hip"][..]));
        assert_eq!(selected(&catalogue, "nn", WGPU), (4, &["new"][..]));
        assert!(!selected(&catalogue, "nn", WGPU).1.contains(&"omitted"));
    }

    #[test]
    fn same_role_duplicates_fail_in_every_order_even_across_an_override() {
        for duplicate in [RegistrationRole::Default, RegistrationRole::Override] {
            let other = if duplicate == RegistrationRole::Default {
                RegistrationRole::Override
            } else {
                RegistrationRole::Default
            };
            for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let roles = [duplicate, other, duplicate];
                let result = resolve(
                    order
                        .into_iter()
                        .map(|i| contribution("nn", WGPU, roles[i], i as u32, &[])),
                    &[],
                );
                assert!(matches!(result, Err(RegistrationError::Duplicate { role, .. }) if role == duplicate));
            }
        }
    }

    #[test]
    fn builtin_names_remain_present_after_logical_names_are_sorted() {
        let nn = Module::registered("nn");
        let binary = Module::registered("binary");
        let catalogue = resolve(
            [
                contribution("aaa", WGPU, RegistrationRole::Default, 0, &[]),
                contribution("nn", WGPU, RegistrationRole::Override, 4, &["new"]),
                Registration::new(RegistrationRole::Default, Module::new("zzz")),
            ],
            &[&nn, &binary],
        )
        .unwrap();
        assert_eq!(
            catalogue.modules().iter().map(Module::name).collect::<Vec<_>>(),
            ["aaa", "binary", "nn", "zzz"]
        );
        assert_eq!(catalogue.module(catalogue.module_id("nn").unwrap()).name(), "nn");
        let binary = catalogue.module_id("binary").unwrap();
        assert!(catalogue.variant(catalogue.backend(WGPU).unwrap(), binary).is_none());
        assert!(catalogue.module_id("zzz").is_some());
    }

    #[test]
    fn direct_namesake_keeps_its_payload_and_has_no_catalogue_id() {
        let module = Module::new("nn").with_variant(Variant::new(WGPU).with_artifact(Payload(99)));
        with_variant(&module, WGPU, |id, variant| {
            assert_eq!(id, None);
            assert_eq!(variant.unwrap().get_artifact::<Payload>().unwrap().0, 99);
        });
        with_variant(&module, BackendKey::CUDA, |id, variant| {
            assert_eq!(id, None);
            assert!(variant.is_none());
        });
    }

    #[test]
    #[should_panic(expected = "duplicate direct backend variant")]
    fn direct_variants_reject_duplicate_backend_keys() {
        let _ = Module::new("nn")
            .with_variant(Variant::new(WGPU))
            .with_variant(Variant::new(WGPU));
    }
}
