# dirs-sys

The manifest, `src/lib.rs`, `src/xdg_user_dirs.rs`, README and license texts
come from [dirs-sys 0.5.0](https://crates.io/crates/dirs-sys/0.5.0)
([upstream revision `8bcd4aa`](https://github.com/dirs-dev/dirs-sys-rs/tree/8bcd4aa2c35990d57a2cff2953793525fc42709c)).
The upstream MIT OR Apache-2.0 license choice and source notices are retained;
see `LICENSE-MIT` and `LICENSE-APACHE`.

Clumsy disables publication and uses standard `Option` equality in the XDG
user-directory parser instead of an extension trait. The `option-ext` crate
is neither included nor required.
