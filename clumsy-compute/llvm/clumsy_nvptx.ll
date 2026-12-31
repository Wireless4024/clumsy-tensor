target triple = "nvptx64-nvidia-cuda"

; The Rust ABI carries generic pointers or 32-bit shared-window addresses.
; Keep the address-space cast and the memory operation in the same module.
; Size and device-side alignment are constants at each monomorphized call;
; the local value need not have the same alignment (e.g. a 16-byte array).
declare void @llvm.assume(i1)
declare void @llvm.memcpy.p0.p1.i64(ptr, ptr addrspace(1), i64, i1 immarg)
declare void @llvm.memcpy.p1.p0.i64(ptr addrspace(1), ptr, i64, i1 immarg)
declare void @llvm.memcpy.p0.p3.i64(ptr, ptr addrspace(3), i64, i1 immarg)
declare void @llvm.memcpy.p3.p0.i64(ptr addrspace(3), ptr, i64, i1 immarg)

define hidden void @clumsy_nvptx_global_load(ptr %out, ptr %p, i64 %bytes, i64 %align) alwaysinline {
  %global = addrspacecast ptr %p to ptr addrspace(1)
  call void @llvm.assume(i1 true) [ "align"(ptr addrspace(1) %global, i64 %align) ]
  ; Keep scalar-word alignment on the load itself: a detached assumption may
  ; not survive control-flow optimization. Local storage can be less aligned.
  ; Other widths and weaker source alignments retain the byte-exact copy.
  %word = icmp eq i64 %bytes, 4
  %aligned = icmp uge i64 %align, 4
  %typed = and i1 %word, %aligned
  br i1 %typed, label %w4, label %other
w4:
  %v4 = load i32, ptr addrspace(1) %global, align 4
  store i32 %v4, ptr %out, align 1
  ret void
other:
  call void @llvm.memcpy.p0.p1.i64(ptr %out, ptr addrspace(1) %global, i64 %bytes, i1 false)
  ret void
}

define hidden void @clumsy_nvptx_global_store(ptr %p, ptr %in, i64 %bytes, i64 %align) alwaysinline {
  %global = addrspacecast ptr %p to ptr addrspace(1)
  call void @llvm.assume(i1 true) [ "align"(ptr addrspace(1) %global, i64 %align) ]
  call void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) %global, ptr %in, i64 %bytes, i1 false)
  ret void
}

; A 16-byte array copy can split into two 64-bit shared accesses. Keep the
; transfer vector-typed in both directions; only the shared side promises %align.
define hidden void @clumsy_nvptx_shared_load(ptr %out, i32 %addr, i64 %bytes, i64 %align) alwaysinline {
  %shared = inttoptr i32 %addr to ptr addrspace(3)
  call void @llvm.assume(i1 true) [ "align"(ptr addrspace(3) %shared, i64 %align) ]
  ; As for global words, preserve alignment on the access. Otherwise an
  ; inlined copy can turn a shared word into four byte loads and shifts.
  %words = icmp uge i64 %align, 4
  br i1 %words, label %typed, label %other
typed:
  switch i64 %bytes, label %other [ i64 4, label %w4  i64 8, label %w8  i64 16, label %packet ]
w4:
  %v4 = load i32, ptr addrspace(3) %shared, align 4
  store i32 %v4, ptr %out, align 1
  ret void
w8:
  ; [f32; 2] promises only word alignment, unlike f64.
  %v8 = load <2 x i32>, ptr addrspace(3) %shared, align 4
  store <2 x i32> %v8, ptr %out, align 1
  ret void
packet:
  %aligned = icmp uge i64 %align, 16
  br i1 %aligned, label %w16, label %other
w16:
  %value = load <2 x i64>, ptr addrspace(3) %shared, align 16
  store <2 x i64> %value, ptr %out, align 1
  ret void
other:
  call void @llvm.memcpy.p0.p3.i64(ptr %out, ptr addrspace(3) %shared, i64 %bytes, i1 false)
  ret void
}

define hidden void @clumsy_nvptx_shared_store(i32 %addr, ptr %in, i64 %bytes, i64 %align) alwaysinline {
  %shared = inttoptr i32 %addr to ptr addrspace(3)
  call void @llvm.assume(i1 true) [ "align"(ptr addrspace(3) %shared, i64 %align) ]
  %packet = icmp eq i64 %bytes, 16
  %aligned = icmp uge i64 %align, 16
  %wide = and i1 %packet, %aligned
  br i1 %wide, label %w16, label %other
w16:
  %value = load <2 x i64>, ptr %in, align 1
  store <2 x i64> %value, ptr addrspace(3) %shared, align 16
  ret void
other:
  call void @llvm.memcpy.p3.p0.i64(ptr addrspace(3) %shared, ptr %in, i64 %bytes, i1 false)
  ret void
}

define hidden ptr @clumsy_nvptx_shared_pointer(i32 %addr) alwaysinline {
  %shared = inttoptr i32 %addr to ptr addrspace(3)
  %generic = addrspacecast ptr addrspace(3) %shared to ptr
  ret ptr %generic
}

define hidden i32 @clumsy_nvptx_shared_address(ptr %p) alwaysinline {
  %shared = addrspacecast ptr %p to ptr addrspace(3)
  %addr = ptrtoint ptr addrspace(3) %shared to i32
  ret i32 %addr
}

; LLVM selects llvm.nvvm.prefetch.global.L2 only from SM90, so this asm leaf
; states its own effects: it may read through its argument and otherwise
; writes only memory the program cannot access. That inaccessible write keeps
; the call from being deleted as a dead read. Ordinary loads may move across
; it; stores that may alias the address stay ordered.
define hidden void @clumsy_nvptx_prefetch_l2(ptr %p) alwaysinline {
  %global = addrspacecast ptr %p to ptr addrspace(1)
  call void asm sideeffect "prefetch.global.L2 [$0];", "l"(ptr addrspace(1) captures(none) %global) #0
  ret void
}

declare void @llvm.nvvm.cp.async.ca.shared.global.4(ptr addrspace(3), ptr addrspace(1))
declare void @llvm.nvvm.cp.async.ca.shared.global.8(ptr addrspace(3), ptr addrspace(1))
declare void @llvm.nvvm.cp.async.cg.shared.global.16(ptr addrspace(3), ptr addrspace(1))

; Width is constant at each SM80+ call. Only the 16-byte transaction uses .cg.
define hidden void @clumsy_nvptx_cp_async(i32 %dst, ptr %src, i32 %width) alwaysinline {
  %d = inttoptr i32 %dst to ptr addrspace(3)
  %s = addrspacecast ptr %src to ptr addrspace(1)
  switch i32 %width, label %invalid [ i32 4, label %w4  i32 8, label %w8  i32 16, label %w16 ]
w4:
  call void @llvm.nvvm.cp.async.ca.shared.global.4(ptr addrspace(3) %d, ptr addrspace(1) %s)
  ret void
w8:
  call void @llvm.nvvm.cp.async.ca.shared.global.8(ptr addrspace(3) %d, ptr addrspace(1) %s)
  ret void
w16:
  call void @llvm.nvvm.cp.async.cg.shared.global.16(ptr addrspace(3) %d, ptr addrspace(1) %s)
  ret void
invalid:
  unreachable
}

declare void @llvm.nvvm.cp.async.ca.shared.global.4.s(ptr addrspace(3), ptr addrspace(1), i32)
declare void @llvm.nvvm.cp.async.ca.shared.global.8.s(ptr addrspace(3), ptr addrspace(1), i32)
declare void @llvm.nvvm.cp.async.cg.shared.global.16.s(ptr addrspace(3), ptr addrspace(1), i32)

; The source operand is aligned bits, not a promise of a live generic pointer.
; Use a literal src-size of zero and never cvta.to.global an absent source.
define hidden void @clumsy_nvptx_cp_async_zero(i32 %dst, i64 %ignored, i32 %width) alwaysinline {
  %d = inttoptr i32 %dst to ptr addrspace(3)
  %s = inttoptr i64 %ignored to ptr addrspace(1)
  switch i32 %width, label %invalid [ i32 4, label %w4  i32 8, label %w8  i32 16, label %w16 ]
w4:
  call void @llvm.nvvm.cp.async.ca.shared.global.4.s(ptr addrspace(3) %d, ptr addrspace(1) %s, i32 0)
  ret void
w8:
  call void @llvm.nvvm.cp.async.ca.shared.global.8.s(ptr addrspace(3) %d, ptr addrspace(1) %s, i32 0)
  ret void
w16:
  call void @llvm.nvvm.cp.async.cg.shared.global.16.s(ptr addrspace(3) %d, ptr addrspace(1) %s, i32 0)
  ret void
invalid:
  unreachable
}

; cp.async with an L2 prefetch-size qualifier (PTX 7.4+), which LLVM's
; intrinsics cannot express. The asm states the intrinsics' effects: it writes
; only the shared destination and reads only the global source. The template
; addresses shared memory through the caller's 32-bit window address. The
; unreferenced pointer operand only names the destination for those effects;
; LLVM still materializes it as a 64-bit value, which ptxas discards as dead.
; Width is constant at each call. The prefetch size folds when the caller's
; hint is constant; otherwise the switch selects it at run time. Only the
; 16-byte transaction uses .cg.
define hidden void @clumsy_nvptx_cp_async_l2(i32 %dst, ptr %src, i32 %width, i32 %prefetch) alwaysinline {
  %d = inttoptr i32 %dst to ptr addrspace(3)
  %s = addrspacecast ptr %src to ptr addrspace(1)
  %key = mul i32 %width, 1000
  %case = add i32 %key, %prefetch
  switch i32 %case, label %invalid [
    i32 4064, label %w4b64  i32 4128, label %w4b128  i32 4256, label %w4b256
    i32 8064, label %w8b64  i32 8128, label %w8b128  i32 8256, label %w8b256
    i32 16064, label %w16b64  i32 16128, label %w16b128  i32 16256, label %w16b256 ]
w4b64:
  call void asm sideeffect "cp.async.ca.shared.global.L2::64B [$0], [$1], 4;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w4b128:
  call void asm sideeffect "cp.async.ca.shared.global.L2::128B [$0], [$1], 4;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w4b256:
  call void asm sideeffect "cp.async.ca.shared.global.L2::256B [$0], [$1], 4;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w8b64:
  call void asm sideeffect "cp.async.ca.shared.global.L2::64B [$0], [$1], 8;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w8b128:
  call void asm sideeffect "cp.async.ca.shared.global.L2::128B [$0], [$1], 8;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w8b256:
  call void asm sideeffect "cp.async.ca.shared.global.L2::256B [$0], [$1], 8;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w16b64:
  call void asm sideeffect "cp.async.cg.shared.global.L2::64B [$0], [$1], 16;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w16b128:
  call void asm sideeffect "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
w16b256:
  call void asm sideeffect "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;", "r,l,l"(i32 %dst, ptr addrspace(1) noalias readonly %s, ptr addrspace(3) noalias writeonly %d) #1
  ret void
invalid:
  unreachable
}

declare float @llvm.tanh.f32(float)

; Permit the SM75+ approximate instruction without relaxing caller arithmetic.
define hidden float @clumsy_nvptx_tanh_approx(float %x) alwaysinline {
  %value = call afn float @llvm.tanh.f32(float %x)
  ret float %value
}

attributes #0 = { nounwind willreturn nocallback memory(argmem: read, inaccessiblemem: readwrite) }
attributes #1 = { nounwind willreturn nocallback memory(argmem: readwrite) }
