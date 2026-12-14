// The selected ABI tables and vendor-header conformance tests share declarations.
// Symbol resolution remains strict: a partially populated table is never exposed.
macro_rules! native_api {
    ($($(#[$meta:meta])* fn $name:ident($($arg:ident:$ty:ty),*)->$result:ty;)+) => {
        pub struct Api {
            _library:libloading::Library,
            $($(#[$meta])* pub $name:unsafe extern "C" fn($($ty),*)->$result,)+
        }
        impl Api {
            /// # Safety
            /// The library must implement this module's documented native ABI.
            pub unsafe fn new<P:AsRef<std::ffi::OsStr>>(path:P)->Result<Self,libloading::Error> {
                let library=unsafe {libloading::Library::new(path.as_ref())}?;
                unsafe {Self::from_library(library)}
            }
            /// # Safety
            /// The library must implement this module's documented native ABI.
            pub unsafe fn from_library<L:Into<libloading::Library>>(library:L)->Result<Self,libloading::Error> {
                let library=library.into();
                $($(#[$meta])* let $name=unsafe {*library.get(concat!(stringify!($name),"\0").as_bytes())?};)+
                Ok(Self {_library:library,$($(#[$meta])* $name,)+})
            }
            $($(#[$meta])*
                /// # Safety
                /// All arguments must satisfy the corresponding native API contract.
                pub unsafe fn $name(&self,$($arg:$ty),*)->$result {
                    unsafe {(self.$name)($($arg),*)}
                }
            )+
        }
    };
}
