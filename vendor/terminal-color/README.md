# Clumsy terminal colors

An independent MIT OR Apache-2.0 adapter over `anstyle`, not a fork or
redistribution of the registry `colored` crate. It uses the Cargo package name
`colored` only so the unmodified `logforth-layout-text` and `xet-runtime`
dependencies can resolve to it. The package is not published or intended as
a general-purpose replacement for the registry API.

The supported surface is foreground ANSI colors on owned strings, including
the bright-blue Xet permission warning and the aligned Logforth severity
field. Check those callers when updating them. License texts for this
implementation are in `LICENSE-MIT` and `LICENSE-APACHE`.
