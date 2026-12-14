//! Generate the NVPTX and AMDGPU atomic leaves that `src/memory/atomic.rs`
//! calls: one `alwaysinline` function per kind and width, with one `switch`
//! case per code combination from `src/memory/atomic/codes.rs`, each writing
//! the `atomicrmw`, `cmpxchg`, atomic `load`/`store` or `fence` with its
//! ordering and syncscope.
use std::fmt::Write;

use crate::atomic_codes::{
    ORDERS,
    RMW,
    SCOPES,
    SPACES,
};

/// A target's spelling of the leaves.
pub struct Target {
    pub triple: &'static str,
    /// LLVM syncscope per scope code; empty is the default system scope.
    pub scopes: [&'static str; SCOPES as usize],
    /// Mark read-modify-write and compare-exchange as accessing device-local
    /// memory only, as the AMDGPU plugin marks rustc's own atomics.
    pub device_local: bool,
    /// Add floating-point values through a compare-exchange loop instead of
    /// `atomicrmw fadd`, which LLVM may select as a native instruction.
    pub float_add_loop: bool,
}

/// NVPTX lowers "block", "device" and the default scope to `.cta`, `.gpu`
/// and `.sys`; `tools/build-atomics.py` checks those forms and the SeqCst
/// fence pairing in the emitted PTX.
pub const NVPTX: Target = Target {
    triple: "nvptx64-nvidia-cuda",
    scopes: ["block", "device", ""],
    device_local: false,
    float_add_loop: false,
};

/// AMDGPU lowers "workgroup", "agent" and the default scope through LLVM's
/// per-generation memory model; `tools/build-atomics-amdgpu.py` checks the
/// forms. `device_local` follows `cfg(clumsy_amdgpu_plugin)`: the leaves join
/// the module after the plugin has run, so they carry its promise themselves.
///
/// Floating-point add uses the compare-exchange loop. On gfx1201, 2^20 F32
/// adds took 130-145 us with native `global_atomic_add_f32` at either scope,
/// 10-13 us with an agent-scope loop over distinct addresses and 30 us with
/// 256 adds per address; native led (2.3 vs 3.3-3.7 ms) only at 16384 adds
/// per address. A system-scope loop beat native only over distinct addresses
/// (61-69 us) and lost under contention (0.8 ms at 256 adds per address,
/// 146-164 ms at 16384). The loop adds with an ordinary `fadd`, so subnormal
/// handling follows the kernel's floating-point mode, as on the CPU.
pub const fn amdgpu(device_local: bool) -> Target {
    Target {
        triple: "amdgcn-amd-amdhsa",
        scopes: ["workgroup", "agent", ""],
        device_local,
        float_add_loop: true,
    }
}

// A failed compare-exchange may not order more strongly than its load half.
fn failure(order: &str) -> &'static str {
    match order {
        "monotonic" | "release" => "monotonic",
        "acquire" | "acq_rel" => "acquire",
        _ => "seq_cst",
    }
}

fn syncscope(target: &Target, scope: u32) -> String {
    match target.scopes[scope as usize] {
        "" => String::new(),
        name => format!(" syncscope(\"{name}\")"),
    }
}

// Mixed-radix key of the selector parameters, most significant first.
fn key(ir: &mut String, selectors: &[(&str, u32)]) -> String {
    let mut key = format!("%{}", selectors[0].0);
    for (index, (selector, count)) in selectors.iter().enumerate().skip(1) {
        writeln!(
            ir,
            "  %k{index}.m = mul i32 {key}, {count}\n  %k{index} = add i32 %k{index}.m, %{selector}"
        )
        .unwrap();
        key = format!("%k{index}");
    }
    key
}

/// One leaf over every state space. `params` follow `ptr %p, i32 %space`;
/// `body` writes the instruction of one selector combination, given the typed
/// pointer, the selector codes and the result name, or `None` when the
/// combination is invalid and its case is left out.
fn leaf(
    ir: &mut String,
    (ret, name, params): (&str, &str, &str),
    selectors: &[(&str, u32)],
    body: &dyn Fn(&str, &[u32], &str) -> Option<String>,
) {
    writeln!(
        ir,
        "define hidden {ret} @{name}(ptr %p, i32 %space{params}) alwaysinline {{\nentry:"
    )
    .unwrap();
    let key = key(ir, selectors);
    let spaces: Vec<_> = (0..SPACES.len()).map(|s| format!("i32 {s}, label %s{s}")).collect();
    writeln!(ir, "  switch i32 %space, label %invalid [ {} ]", spaces.join("  ")).unwrap();
    let combinations: u32 = selectors.iter().map(|(_, count)| count).product();
    for (space, address_space) in SPACES.iter().enumerate() {
        writeln!(ir, "s{space}:").unwrap();
        let pointer = if *address_space == 0 {
            "ptr %p".to_owned()
        } else {
            writeln!(
                ir,
                "  %p{space} = addrspacecast ptr %p to ptr addrspace({address_space})"
            )
            .unwrap();
            format!("ptr addrspace({address_space}) %p{space}")
        };
        let (mut cases, mut blocks) = (Vec::new(), String::new());
        for code in 0..combinations {
            let mut values = vec![0; selectors.len()];
            let mut rest = code;
            for (slot, (_, count)) in selectors.iter().enumerate().rev() {
                values[slot] = rest % count;
                rest /= count;
            }
            let result = format!("%r{space}.{code}");
            let Some(instruction) = body(&pointer, &values, &result) else {
                continue;
            };
            cases.push(format!("i32 {code}, label %s{space}.{code}"));
            let ret = if ret == "void" {
                "void".to_owned()
            } else {
                format!("{ret} {result}")
            };
            writeln!(blocks, "s{space}.{code}:\n{instruction}\n  ret {ret}").unwrap();
        }
        writeln!(
            ir,
            "  switch i32 {key}, label %invalid [ {} ]\n{blocks}",
            cases.join("  ")
        )
        .unwrap();
    }
    writeln!(ir, "invalid:\n  unreachable\n}}\n").unwrap();
}

/// The IR module of every leaf for `target`.
pub fn generate(target: &Target) -> String {
    let mut ir = format!(
        "; Generated by clumsy-compute/build/atomic_ir.rs.\ntarget triple = \"{}\"\n\n",
        target.triple
    );
    let orders = ORDERS.len() as u32;
    let scope = |code| syncscope(target, code);
    let marks = if target.device_local {
        ", !amdgpu.no.fine.grained.memory !0, !amdgpu.no.remote.memory !0"
    } else {
        ""
    };
    for int in ["i32", "i64"] {
        let align = if int == "i32" { 4 } else { 8 };
        leaf(
            &mut ir,
            (
                int,
                &format!("clumsy_atomic_rmw_{int}"),
                &format!(", i32 %op, {int} %v, i32 %order, i32 %scope"),
            ),
            &[("op", RMW.len() as u32), ("order", orders), ("scope", SCOPES)],
            &|pointer, v, r| {
                let (op, order) = (RMW[v[0] as usize], ORDERS[v[1] as usize]);
                Some(format!(
                    "  {r} = atomicrmw {op} {pointer}, {int} %v{} {order}, align {align}{marks}",
                    scope(v[2])
                ))
            },
        );
        leaf(
            &mut ir,
            (
                int,
                &format!("clumsy_atomic_cas_{int}"),
                &format!(", {int} %expected, {int} %desired, i32 %order, i32 %scope"),
            ),
            &[("order", orders), ("scope", SCOPES)],
            &|pointer, v, r| {
                let order = ORDERS[v[0] as usize];
                Some(format!(
                    "  {r}.pair = cmpxchg {pointer}, {int} %expected, {int} %desired{} {order} {}, align {align}{marks}\n  {r} = extractvalue {{ {int}, i1 }} {r}.pair, 0",
                    scope(v[1]),
                    failure(order)
                ))
            },
        );
        leaf(
            &mut ir,
            (int, &format!("clumsy_atomic_load_{int}"), ", i32 %order, i32 %scope"),
            &[("order", orders), ("scope", SCOPES)],
            &|pointer, v, r| {
                let order = ORDERS[v[0] as usize];
                matches!(order, "monotonic" | "acquire" | "seq_cst").then(|| {
                    format!(
                        "  {r} = load atomic {int}, {pointer}{} {order}, align {align}",
                        scope(v[1])
                    )
                })
            },
        );
        leaf(
            &mut ir,
            (
                "void",
                &format!("clumsy_atomic_store_{int}"),
                &format!(", {int} %v, i32 %order, i32 %scope"),
            ),
            &[("order", orders), ("scope", SCOPES)],
            &|pointer, v, _| {
                let order = ORDERS[v[0] as usize];
                matches!(order, "monotonic" | "release" | "seq_cst").then(|| {
                    format!(
                        "  store atomic {int} %v, {pointer}{} {order}, align {align}",
                        scope(v[1])
                    )
                })
            },
        );
    }
    for (float, int, name, align) in [("float", "i32", "f32", 4), ("double", "i64", "f64", 8)] {
        leaf(
            &mut ir,
            (
                float,
                &format!("clumsy_atomic_fadd_{name}"),
                &format!(", {float} %v, i32 %order, i32 %scope"),
            ),
            &[("order", orders), ("scope", SCOPES)],
            &|pointer, v, r| {
                let (order, scope) = (ORDERS[v[0] as usize], scope(v[1]));
                if !target.float_add_loop {
                    return Some(format!(
                        "  {r} = atomicrmw fadd {pointer}, {float} %v{scope} {order}, align {align}{marks}"
                    ));
                }
                // Relaxed first read, then retry from each observed value until
                // the exchange succeeds with the requested ordering.
                let l = &r[1..];
                Some(format!(
                    "  br label %{l}.start\n{l}.start:\n  {r}.first = load atomic {int}, {pointer}{scope} monotonic, align {align}\n  br label %{l}.loop\n{l}.loop:\n  {r}.old = phi {int} [ {r}.first, %{l}.start ], [ {r}.seen, %{l}.loop ]\n  {r}.value = bitcast {int} {r}.old to {float}\n  {r}.sum = fadd {float} {r}.value, %v\n  {r}.new = bitcast {float} {r}.sum to {int}\n  {r}.pair = cmpxchg weak {pointer}, {int} {r}.old, {int} {r}.new{scope} {order} monotonic, align {align}{marks}\n  {r}.seen = extractvalue {{ {int}, i1 }} {r}.pair, 0\n  {r}.done = extractvalue {{ {int}, i1 }} {r}.pair, 1\n  br i1 {r}.done, label %{l}.exit, label %{l}.loop\n{l}.exit:\n  {r} = bitcast {int} {r}.old to {float}"
                ))
            },
        );
    }
    // A fence has no address or space; Relaxed has no fence.
    writeln!(
        ir,
        "define hidden void @clumsy_atomic_fence(i32 %order, i32 %scope) alwaysinline {{\nentry:"
    )
    .unwrap();
    let key = key(&mut ir, &[("order", orders), ("scope", SCOPES)]);
    let (mut cases, mut blocks) = (Vec::new(), String::new());
    for (code, order) in ORDERS.iter().enumerate().skip(1) {
        for s in 0..SCOPES {
            let case = code as u32 * SCOPES + s;
            cases.push(format!("i32 {case}, label %f{case}"));
            writeln!(blocks, "f{case}:\n  fence{} {order}\n  ret void", scope(s)).unwrap();
        }
    }
    writeln!(
        ir,
        "  switch i32 {key}, label %invalid [ {} ]\n{blocks}invalid:\n  unreachable\n}}",
        cases.join("  ")
    )
    .unwrap();
    if target.device_local {
        ir.push_str("\n!0 = !{}\n");
    }
    ir
}
