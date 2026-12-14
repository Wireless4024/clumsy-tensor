//! Typed action choices decoded from categorical model outputs.

use crate::Result;
use std::fmt::Debug;

/// A finite set of actions represented by categorical policy outputs.
///
/// `from_logit` takes the selected output index, not the floating-point logit.
/// Every index in `0..ACTIONS` must name one action, and `to_logit` must invert
/// that mapping. Reject an invalid index here, before it reaches the application.
/// [`crate::discrete_actions!`] implements this contract for a fieldless enum.
pub trait DiscreteAction: Copy + Debug + Send + 'static {
    const ACTIONS: usize;

    fn from_logit(logit: u32) -> Result<Self>;
    fn to_logit(&self) -> u32;
}

/// Define named actions in policy-output order.
///
/// The generated enum derives `Clone`, `Copy`, `Debug`, `PartialEq` and `Eq`.
/// Decoding uses a checked lookup, so no enum-layout assumptions or unsafe casts
/// are needed. Reordering variants changes their policy indices.
///
/// ```
/// use clumsy_nn::{DiscreteAction, discrete_actions};
///
/// discrete_actions! {
///     /// The moves available to a grid agent.
///     pub enum Move { Left, Stay, Right }
/// }
///
/// assert_eq!(Move::ACTIONS, 3);
/// assert_eq!(Move::from_logit(2).unwrap(), Move::Right);
/// assert_eq!(Move::Stay.to_logit(), 1);
/// assert!(Move::from_logit(3).is_err());
/// ```
#[macro_export]
macro_rules! discrete_actions {
    ($(#[$meta:meta])* $visibility:vis enum $name:ident { $($variant:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        $visibility enum $name { $($variant),+ }

        impl $crate::DiscreteAction for $name {
            const ACTIONS: usize = {
                let count = [$(Self::$variant),+].len();
                assert!(count - 1 <= u32::MAX as usize, "action indices must fit U32");
                count
            };

            fn from_logit(logit: u32) -> $crate::Result<Self> {
                $crate::action::decode_action(&[$(Self::$variant),+], logit, stringify!($name))
            }

            fn to_logit(&self) -> u32 {
                *self as u32
            }
        }
    };
}

// Macro expansion must not require the caller to depend on anyhow directly.
#[doc(hidden)]
pub fn decode_action<T: Copy>(actions: &[T], logit: u32, name: &str) -> Result<T> {
    actions
        .get(logit as usize)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("{name}::from_logit: invalid action index {logit}"))
}
