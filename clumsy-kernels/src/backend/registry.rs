//! Linked provider discovery, separate from configured execution owners.
//!
//! Factories construct descriptors only and must return the same keys on every
//! thread. They must not query this registry while it is being constructed.
//! The registered function has a checked descriptor return type:
//! ```compile_fail
//! #[clumsy_kernels::register_backend]
//! fn wrong() -> u32 { 3 }
//! ```
//! Registration has no precedence or configuration arguments:
//! ```compile_fail
//! #[clumsy_kernels::register_backend(default)]
//! fn wrong() -> clumsy_kernels::backend::DynamicDevice { unreachable!() }
//! ```

use super::{
    Adapter,
    Backend,
    ErasedDevice,
};
use crate::BackendKey;
use anyhow::Result;
use core::{
    cell::LazyCell,
    fmt,
};
use std::{
    boxed::Box,
    rc::Rc,
    vec::Vec,
};

/// Provider/vtable descriptor, not an initialized device. Its backend key is
/// also its selection name. Construction does not open hardware; [`Self::init`]
/// receives the caller's opaque argument string without parsing or trimming it.
#[derive(Clone, Copy)]
pub struct DynamicDevice {
    key: BackendKey,
    initialize: fn(&str) -> Result<Rc<dyn ErasedDevice>>,
}

impl DynamicDevice {
    pub const fn of<B: Backend>() -> Self {
        Self {
            key: B::KEY,
            initialize: initialize_backend::<B>,
        }
    }

    pub const fn key(&self) -> BackendKey {
        self.key
    }

    pub const fn name(&self) -> &'static str {
        self.key.name()
    }

    /// Initialize an independent execution owner. The resulting adapter retains
    /// its concrete device and identities; later work does not rediscover this
    /// descriptor. Backend initialization errors propagate unchanged.
    pub fn init(&self, arguments: &str) -> Result<Rc<dyn ErasedDevice>> {
        (self.initialize)(arguments)
    }
}

fn initialize_backend<B: Backend>(arguments: &str) -> Result<Rc<dyn ErasedDevice>> {
    Ok(Rc::new(Adapter::<B>::new(B::init(arguments)?)))
}

/// Linked descriptor factories. Use [`with_providers`] for the frozen result,
/// not linker iteration order. A dependency must be linked by an explicit
/// source reference, such as `extern crate my_backend as _;` in its consumer.
#[linkme::distributed_slice]
pub static DYNAMIC_DEVICES: [fn() -> DynamicDevice];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DuplicateProvider(BackendKey);

impl fmt::Display for DuplicateProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "duplicate dynamic backend provider: {}", self.0)
    }
}

impl std::error::Error for DuplicateProvider {}

fn resolve(
    factories: impl IntoIterator<Item = fn() -> DynamicDevice>,
) -> core::result::Result<Box<[DynamicDevice]>, DuplicateProvider> {
    let mut providers: Vec<_> = factories.into_iter().map(|factory| factory()).collect();
    providers.sort_unstable_by_key(DynamicDevice::key);
    if let Some(pair) = providers.windows(2).find(|pair| pair[0].key == pair[1].key) {
        return Err(DuplicateProvider(pair[0].key));
    }
    Ok(providers.into_boxed_slice())
}

std::thread_local! {
    static PROVIDERS: LazyCell<core::result::Result<Box<[DynamicDevice]>, DuplicateProvider>> =
        const { LazyCell::new(|| resolve(DYNAMIC_DEVICES.iter().copied())) };
}

/// Visit this thread's immutable, name-sorted descriptors. Every linked factory
/// runs once on first discovery, including when validation reports duplicates.
/// Discovery never initializes a device. Descriptors and owners have no
/// `Send + Sync` requirement.
pub fn with_providers<R>(visit: impl FnOnce(&[DynamicDevice]) -> R) -> Result<R> {
    PROVIDERS.with(|providers| match &**providers {
        Ok(providers) => Ok(visit(providers)),
        Err(error) => Err((*error).into()),
    })
}

/// Select a provider and initialize it with the exact supplied arguments. An
/// unknown name returns `None`; discovery and backend initialization failures
/// return errors. Initialization runs after releasing the registry's TLS borrow.
/// Built-in device selectors should be resolved before calling this function.
pub fn initialize(name: &str, arguments: &str) -> Result<Option<Rc<dyn ErasedDevice>>> {
    let descriptor = with_providers(|providers| {
        providers
            .binary_search_by(|provider| provider.name().cmp(name))
            .ok()
            .map(|index| providers[index])
    })?;
    descriptor.map(|provider| provider.init(arguments)).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::{
            Cell,
            RefCell,
        },
        string::{
            String,
            ToString,
        },
    };

    const FIXTURE: BackendKey = BackendKey::new("registry-test-fixture");
    std::thread_local! {
        static FACTORY_CALLS: Cell<usize> = const { Cell::new(0) };
        static INITIALIZATIONS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn reject_initialization(arguments: &str) -> Result<Rc<dyn ErasedDevice>> {
        INITIALIZATIONS.with_borrow_mut(|calls| calls.push(String::from(arguments)));
        // Initializers may consult the completed registry; factories may not.
        assert!(with_providers(|providers| providers
            .iter()
            .any(|provider| provider.key() == FIXTURE))?);
        anyhow::bail!("fixture initialization failure")
    }

    fn fixture() -> DynamicDevice {
        FACTORY_CALLS.with(|calls| calls.set(calls.get() + 1));
        DynamicDevice {
            key: FIXTURE,
            initialize: reject_initialization,
        }
    }

    #[linkme::distributed_slice(DYNAMIC_DEVICES)]
    static FIXTURE_FACTORY: fn() -> DynamicDevice = fixture;

    fn first() -> DynamicDevice {
        DynamicDevice {
            key: BackendKey::new("a"),
            initialize: reject_initialization,
        }
    }

    fn second() -> DynamicDevice {
        DynamicDevice {
            key: BackendKey::new("b"),
            initialize: reject_initialization,
        }
    }

    #[test]
    fn resolution_sorts_keys_and_rejects_duplicates() {
        let providers = resolve([second as fn() -> DynamicDevice, first]).unwrap();
        assert_eq!(
            providers.iter().map(DynamicDevice::name).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(matches!(
            resolve([first as fn() -> DynamicDevice, second, first]),
            Err(DuplicateProvider(key)) if key == BackendKey::new("a")
        ));
    }

    #[test]
    fn descriptors_are_built_once_per_thread_without_initialization() {
        for _ in 0..2 {
            std::thread::spawn(|| -> Result<()> {
                assert_eq!(FACTORY_CALLS.get(), 0);
                for _ in 0..2 {
                    assert!(with_providers(|providers| providers
                        .iter()
                        .any(|provider| provider.key() == FIXTURE))?);
                }
                assert!(initialize("registry-test-unknown", "unused")?.is_none());
                assert_eq!(FACTORY_CALLS.get(), 1);
                INITIALIZATIONS.with_borrow(|calls| assert!(calls.is_empty()));
                Ok(())
            })
            .join()
            .unwrap()
            .unwrap();
        }
    }

    #[test]
    fn initialization_preserves_arguments_and_propagates_errors() {
        std::thread::spawn(|| {
            let arguments = "adapter=0, profile=baseline, nested=(a,b), utf8=\u{2713}\n";
            let error = initialize(FIXTURE.name(), arguments)
                .err()
                .expect("fixture initialization must fail");
            assert_eq!(error.to_string(), "fixture initialization failure");
            INITIALIZATIONS.with_borrow(|calls| assert_eq!(calls.as_slice(), [arguments]));
            assert_eq!(FACTORY_CALLS.get(), 1);
        })
        .join()
        .unwrap();
    }
}
