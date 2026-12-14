//! Selector codes shared by the generated atomic IR leaves
//! (`build/atomic_ir.rs`) and their callers (`memory/atomic.rs`). A code is the
//! index of its entry in the tables below.

/// LLVM address space of each state space: global, shared and generic.
pub const SPACES: [u32; 3] = [1, 3, 0];
pub const GLOBAL: u32 = 0;
pub const SHARED: u32 = 1;
pub const GENERIC: u32 = 2;

/// `atomicrmw` operations on integers. Min/Max are signed, UMin/UMax unsigned.
pub const RMW: [&str; 10] = ["xchg", "add", "sub", "and", "or", "xor", "max", "min", "umax", "umin"];
pub const XCHG: u32 = 0;
pub const ADD: u32 = 1;
pub const SUB: u32 = 2;
pub const AND: u32 = 3;
pub const OR: u32 = 4;
pub const XOR: u32 = 5;
pub const MAX: u32 = 6;
pub const MIN: u32 = 7;
pub const UMAX: u32 = 8;
pub const UMIN: u32 = 9;

/// LLVM orderings, weakest first.
pub const ORDERS: [&str; 5] = ["monotonic", "acquire", "release", "acq_rel", "seq_cst"];
pub const RELAXED: u32 = 0;
pub const ACQUIRE: u32 = 1;
pub const RELEASE: u32 = 2;
pub const ACQ_REL: u32 = 3;
pub const SEQ_CST: u32 = 4;

/// Scope codes in `Scope` order: Workgroup, Device, System. Each target names
/// its own syncscopes for them.
pub const SCOPES: u32 = 3;
pub const BLOCK: u32 = 0;
pub const DEVICE: u32 = 1;
pub const SYSTEM: u32 = 2;
