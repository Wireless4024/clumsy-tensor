// The selected ABI tables and vendor-header conformance tests share declarations.
// Symbol resolution remains strict: a partially populated table is never exposed.
// After its required functions a table may name two kinds of entry point that some
// supported libraries lack:
// - `or_older:` entries resolve under the listed name, or else under the older name after `=`, which has the same
//   prototype. One of the two is still required.
// - `optional:` entries are `None` when the library does not export them. They get no call wrapper, so every caller
//   decides what their absence means.
macro_rules! native_api {
    (
        $($(#[$meta:meta])* fn $name:ident($($arg:ident:$ty:ty),*)->$result:ty;)+
        $(or_older: $(fn $new:ident($($new_arg:ident:$new_ty:ty),*)->$new_result:ty=$old:ident;)+)?
        $(optional: $(fn $maybe:ident($($maybe_arg:ident:$maybe_ty:ty),*)->$maybe_result:ty;)+)?
    ) => {
        pub struct Api {
            _library:libloading::Library,
            $($(#[$meta])* pub $name:unsafe extern "C" fn($($ty),*)->$result,)+
            $($(pub $new:unsafe extern "C" fn($($new_ty),*)->$new_result,)+)?
            $($(pub $maybe:Option<unsafe extern "C" fn($($maybe_ty),*)->$maybe_result>,)+)?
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
                $($(let $new=match unsafe {library.get(concat!(stringify!($new),"\0").as_bytes())} {
                    Ok(symbol)=>*symbol,
                    Err(_)=>unsafe {*library.get(concat!(stringify!($old),"\0").as_bytes())?},
                };)+)?
                $($(let $maybe=unsafe {library.get(concat!(stringify!($maybe),"\0").as_bytes())}.ok().map(|symbol|*symbol);)+)?
                Ok(Self {_library:library,$($(#[$meta])* $name,)+$($($new,)+)?$($($maybe,)+)?})
            }
            $($(#[$meta])*
                /// # Safety
                /// All arguments must satisfy the corresponding native API contract.
                pub unsafe fn $name(&self,$($arg:$ty),*)->$result {
                    unsafe {(self.$name)($($arg),*)}
                }
            )+
            $($(
                /// # Safety
                /// All arguments must satisfy the corresponding native API contract.
                pub unsafe fn $new(&self,$($new_arg:$new_ty),*)->$new_result {
                    unsafe {(self.$new)($($new_arg),*)}
                }
            )+)?
        }
    };
}
