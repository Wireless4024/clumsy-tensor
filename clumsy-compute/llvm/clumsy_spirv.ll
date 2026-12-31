; Compute-owned linked leaves for the portable U32/F32 shader profile.
; build.rs assembles this module and declares it with the other device libraries.
; The artifact builder retains the donor DataLayout until pointer aggregates vanish.
target triple = "spirv-unknown-vulkan1.2-compute"

declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0), i32)
declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1), i32)

; A storage leaf's byte offset is signed and relative to the root word. Its word
; is the absolute byte offset shifted right logically, exact for any word of a
; binding below 4 GiB: Naga translates an arithmetic shift of a U32 value into
; WGSL's logical one. The lane is the low two bits.
; Immutable bindings use ordinary word reads. Their contract excludes writes
; to every overlapping physical word for the duration of the dispatch.
define i32 @__clumsy_spv_load_bits_readonly(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 %base_word, i32 %byte_offset, i32 %count) alwaysinline {
entry:
  %root_byte = shl i32 %base_word, 2
  %absolute = add i32 %root_byte, %byte_offset
  %word = lshr i32 %absolute, 2
  %low_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 %word)
  %low = load i32, ptr addrspace(11) %low_ptr, align 4
  %lane = and i32 %byte_offset, 3
  %shift = shl i32 %lane, 3
  %low_bits = lshr i32 %low, %shift
  %end = add i32 %lane, %count
  %crosses = icmp ugt i32 %end, 4
  br i1 %crosses, label %cross_word, label %done
cross_word:
  %next_word = add i32 %word, 1
  %high_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 %next_word)
  %high = load i32, ptr addrspace(11) %high_ptr, align 4
  %left_shift = sub i32 32, %shift
  %high_bits = shl i32 %high, %left_shift
  %joined = or i32 %low_bits, %high_bits
  br label %done
done:
  %bits = phi i32 [ %low_bits, %entry ], [ %joined, %cross_word ]
  %width = shl i32 %count, 3
  %unused_bits = sub i32 32, %width
  %mask = lshr i32 -1, %unused_bits
  %result = and i32 %bits, %mask
  ret i32 %result
}

; Count is 1, 2 or 4. Physical storage is initialized and padded to whole U32
; words. Atomic word reads preserve byte-disjoint reads alongside neighboring
; masked writes. The second word is touched only when the value spans it.
define i32 @__clumsy_spv_load_bits(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %base_word, i32 %byte_offset, i32 %count) alwaysinline {
entry:
  %root_byte = shl i32 %base_word, 2
  %absolute = add i32 %root_byte, %byte_offset
  %word = lshr i32 %absolute, 2
  %low_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %word)
  %low = load atomic i32, ptr addrspace(11) %low_ptr syncscope("device") monotonic, align 4
  %lane = and i32 %byte_offset, 3
  %shift = shl i32 %lane, 3
  %low_bits = lshr i32 %low, %shift
  %end = add i32 %lane, %count
  %crosses = icmp ugt i32 %end, 4
  br i1 %crosses, label %cross_word, label %done
cross_word:
  %next_word = add i32 %word, 1
  %high_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %next_word)
  %high = load atomic i32, ptr addrspace(11) %high_ptr syncscope("device") monotonic, align 4
  ; A crossing value has a nonzero lane, so both shifts are below 32.
  %left_shift = sub i32 32, %shift
  %high_bits = shl i32 %high, %left_shift
  %joined = or i32 %low_bits, %high_bits
  br label %done
done:
  %bits = phi i32 [ %low_bits, %entry ], [ %joined, %cross_word ]
  %width = shl i32 %count, 3
  %unused_bits = sub i32 32, %width
  %mask = lshr i32 -1, %unused_bits
  %result = and i32 %bits, %mask
  ret i32 %result
}

; Partial stores preserve independently owned neighboring bytes with the same
; disjoint-mask atomic AND/OR contract as the descriptor memory adapter.
define void @__clumsy_spv_store_bits(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %base_word, i32 %byte_offset, i32 %bits, i32 %count) alwaysinline {
entry:
  %root_byte = shl i32 %base_word, 2
  %absolute = add i32 %root_byte, %byte_offset
  %word = lshr i32 %absolute, 2
  %low_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %word)
  %lane = and i32 %byte_offset, 3
  %aligned = icmp eq i32 %lane, 0
  %full_width = icmp eq i32 %count, 4
  %full_word = and i1 %aligned, %full_width
  br i1 %full_word, label %whole_word, label %partial
whole_word:
  store i32 %bits, ptr addrspace(11) %low_ptr, align 4
  ret void
partial:
  %available = sub i32 4, %lane
  %fits = icmp ule i32 %count, %available
  %first_count = select i1 %fits, i32 %count, i32 %available
  %first_width = shl i32 %first_count, 3
  %first_unused = sub i32 32, %first_width
  %first_mask_unshifted = lshr i32 -1, %first_unused
  %shift = shl i32 %lane, 3
  %first_mask = shl i32 %first_mask_unshifted, %shift
  %first_clear = xor i32 %first_mask, -1
  %shifted_bits = shl i32 %bits, %shift
  %first_bits = and i32 %shifted_bits, %first_mask
  %old_clear = atomicrmw and ptr addrspace(11) %low_ptr, i32 %first_clear syncscope("device") monotonic, align 4
  %old_set = atomicrmw or ptr addrspace(11) %low_ptr, i32 %first_bits syncscope("device") monotonic, align 4
  br i1 %fits, label %done, label %cross_word
cross_word:
  %next_word = add i32 %word, 1
  %high_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %next_word)
  %remaining = sub i32 %count, %first_count
  %last_width = shl i32 %remaining, 3
  %last_unused = sub i32 32, %last_width
  %last_mask = lshr i32 -1, %last_unused
  %last_clear = xor i32 %last_mask, -1
  %remaining_bits = lshr i32 %bits, %first_width
  %last_bits = and i32 %remaining_bits, %last_mask
  %old_high_clear = atomicrmw and ptr addrspace(11) %high_ptr, i32 %last_clear syncscope("device") monotonic, align 4
  %old_high_set = atomicrmw or ptr addrspace(11) %high_ptr, i32 %last_bits syncscope("device") monotonic, align 4
  br label %done
done:
  ret void
}

; One whole word of a binding, read where the read has to stay a call until
; inlining: a direct load in each arm of a branch would be merged into one
; load through a pointer chosen between two bindings.
define i32 @__clumsy_spv_load_word_readonly(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 %word) alwaysinline {
  %pointer = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 %word)
  %bits = load i32, ptr addrspace(11) %pointer, align 4
  ret i32 %bits
}

define i32 @__clumsy_spv_load_word(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %word) alwaysinline {
  %pointer = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 %word)
  %bits = load i32, ptr addrspace(11) %pointer, align 4
  ret i32 %bits
}

; Workgroup variables hold the same packed U32 words. A leaf addresses them
; through a plain U32 pointer because it does not know a declaration's length;
; the artifact pass makes each address an access chain after inlining.
define i32 @__clumsy_spv_workgroup_load_word(ptr addrspace(3) %words, i32 %word) alwaysinline {
  %pointer = getelementptr i32, ptr addrspace(3) %words, i32 %word
  %bits = load i32, ptr addrspace(3) %pointer, align 4
  ret i32 %bits
}

define void @__clumsy_spv_workgroup_store_word(ptr addrspace(3) %words, i32 %word, i32 %bits) alwaysinline {
  %pointer = getelementptr i32, ptr addrspace(3) %words, i32 %word
  store i32 %bits, ptr addrspace(3) %pointer, align 4
  ret void
}

; Count is 1, 2 or 4, with the storage leaves' contract: atomic word reads stay
; defined beside a neighbor's masked write of other bytes, and the second word
; is touched only when the value spans it.
define i32 @__clumsy_spv_workgroup_load_bits(ptr addrspace(3) %words, i32 %byte_offset, i32 %count) alwaysinline {
entry:
  %word = lshr i32 %byte_offset, 2
  %low_ptr = getelementptr i32, ptr addrspace(3) %words, i32 %word
  %low = load atomic i32, ptr addrspace(3) %low_ptr syncscope("workgroup") monotonic, align 4
  %lane = and i32 %byte_offset, 3
  %shift = shl i32 %lane, 3
  %low_bits = lshr i32 %low, %shift
  %end = add i32 %lane, %count
  %crosses = icmp ugt i32 %end, 4
  br i1 %crosses, label %cross_word, label %done
cross_word:
  %next_word = add i32 %word, 1
  %high_ptr = getelementptr i32, ptr addrspace(3) %words, i32 %next_word
  %high = load atomic i32, ptr addrspace(3) %high_ptr syncscope("workgroup") monotonic, align 4
  ; A crossing value has a nonzero lane, so both shifts are below 32.
  %left_shift = sub i32 32, %shift
  %high_bits = shl i32 %high, %left_shift
  %joined = or i32 %low_bits, %high_bits
  br label %done
done:
  %bits = phi i32 [ %low_bits, %entry ], [ %joined, %cross_word ]
  %width = shl i32 %count, 3
  %unused_bits = sub i32 32, %width
  %mask = lshr i32 -1, %unused_bits
  %result = and i32 %bits, %mask
  ret i32 %result
}

; Partial stores preserve a neighbor's bytes with disjoint-mask atomic AND/OR.
; The two updates are separate: nothing may read the stored bytes between them.
define void @__clumsy_spv_workgroup_store_bits(ptr addrspace(3) %words, i32 %byte_offset, i32 %bits, i32 %count) alwaysinline {
entry:
  %word = lshr i32 %byte_offset, 2
  %low_ptr = getelementptr i32, ptr addrspace(3) %words, i32 %word
  %lane = and i32 %byte_offset, 3
  %aligned = icmp eq i32 %lane, 0
  %full_width = icmp eq i32 %count, 4
  %full_word = and i1 %aligned, %full_width
  br i1 %full_word, label %whole_word, label %partial
whole_word:
  store i32 %bits, ptr addrspace(3) %low_ptr, align 4
  ret void
partial:
  %available = sub i32 4, %lane
  %fits = icmp ule i32 %count, %available
  %first_count = select i1 %fits, i32 %count, i32 %available
  %first_width = shl i32 %first_count, 3
  %first_unused = sub i32 32, %first_width
  %first_mask_unshifted = lshr i32 -1, %first_unused
  %shift = shl i32 %lane, 3
  %first_mask = shl i32 %first_mask_unshifted, %shift
  %first_clear = xor i32 %first_mask, -1
  %shifted_bits = shl i32 %bits, %shift
  %first_bits = and i32 %shifted_bits, %first_mask
  %old_clear = atomicrmw and ptr addrspace(3) %low_ptr, i32 %first_clear syncscope("workgroup") monotonic, align 4
  %old_set = atomicrmw or ptr addrspace(3) %low_ptr, i32 %first_bits syncscope("workgroup") monotonic, align 4
  br i1 %fits, label %done, label %cross_word
cross_word:
  %next_word = add i32 %word, 1
  %high_ptr = getelementptr i32, ptr addrspace(3) %words, i32 %next_word
  %remaining = sub i32 %count, %first_count
  %last_width = shl i32 %remaining, 3
  %last_unused = sub i32 32, %last_width
  %last_mask = lshr i32 -1, %last_unused
  %last_clear = xor i32 %last_mask, -1
  %remaining_bits = lshr i32 %bits, %first_width
  %last_bits = and i32 %remaining_bits, %last_mask
  %old_high_clear = atomicrmw and ptr addrspace(3) %high_ptr, i32 %last_clear syncscope("workgroup") monotonic, align 4
  %old_high_set = atomicrmw or ptr addrspace(3) %high_ptr, i32 %last_bits syncscope("workgroup") monotonic, align 4
  br label %done
done:
  ret void
}

declare i32 @llvm.spv.thread.id.in.group.i32(i32)
declare i32 @llvm.spv.group.id.i32(i32)
declare i32 @llvm.spv.num.workgroups.i32(i32)
define i32 @__clumsy_spv_local_invocation_id_x() alwaysinline {
  %v = call i32 @llvm.spv.thread.id.in.group.i32(i32 0)
  ret i32 %v
}
define i32 @__clumsy_spv_local_invocation_id_y() alwaysinline {
  %v = call i32 @llvm.spv.thread.id.in.group.i32(i32 1)
  ret i32 %v
}
define i32 @__clumsy_spv_local_invocation_id_z() alwaysinline {
  %v = call i32 @llvm.spv.thread.id.in.group.i32(i32 2)
  ret i32 %v
}
define i32 @__clumsy_spv_workgroup_id_x() alwaysinline {
  %v = call i32 @llvm.spv.group.id.i32(i32 0)
  ret i32 %v
}
define i32 @__clumsy_spv_workgroup_id_y() alwaysinline {
  %v = call i32 @llvm.spv.group.id.i32(i32 1)
  ret i32 %v
}
define i32 @__clumsy_spv_workgroup_id_z() alwaysinline {
  %v = call i32 @llvm.spv.group.id.i32(i32 2)
  ret i32 %v
}
define i32 @__clumsy_spv_num_workgroups_x() alwaysinline {
  %v = call i32 @llvm.spv.num.workgroups.i32(i32 0)
  ret i32 %v
}
define i32 @__clumsy_spv_num_workgroups_y() alwaysinline {
  %v = call i32 @llvm.spv.num.workgroups.i32(i32 1)
  ret i32 %v
}
define i32 @__clumsy_spv_num_workgroups_z() alwaysinline {
  %v = call i32 @llvm.spv.num.workgroups.i32(i32 2)
  ret i32 %v
}
; Definitions are supplied from the entry's configured workgroup dimensions.
declare i32 @__clumsy_spv_workgroup_size_x()
declare i32 @__clumsy_spv_workgroup_size_y()
declare i32 @__clumsy_spv_workgroup_size_z()

; Workgroup rendezvous that also orders workgroup-memory accesses. The leaf
; carries the intrinsic's convergence, so a call is never duplicated into paths
; that only some invocations take, inlined or not. LLVM declares the intrinsic
; nosync: the artifact pass keeps workgroup variables external through
; optimization so their loads and stores stay on their side of it.
declare void @llvm.spv.group.memory.barrier.with.group.sync()
define void @__clumsy_spv_workgroup_barrier() convergent alwaysinline {
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  ret void
}

; LLVM 23 exposes the KHR matrix types for shaders but recognizes the
; operation builtins only for OpenCL. The shader encoder resolves these
; typed imports before spirv-opt. byref keeps pointees as U32 words.
%MA = type target("spirv.CooperativeMatrixKHR", bfloat, 3, 16, 16, 0)
%MB = type target("spirv.CooperativeMatrixKHR", bfloat, 3, 16, 16, 1)
%MC = type target("spirv.CooperativeMatrixKHR", float, 3, 16, 16, 2)
declare %MC @__clumsy_matrix_splat(float) convergent
declare %MA @__clumsy_matrix_load_a(ptr addrspace(11) byref(i32), i32, i32) convergent
declare %MB @__clumsy_matrix_load_b(ptr addrspace(11) byref(i32), i32, i32) convergent
declare %MA @__clumsy_matrix_load_shared_a(ptr addrspace(3) byref(i32), i32, i32) convergent
declare %MB @__clumsy_matrix_load_shared_b(ptr addrspace(3) byref(i32), i32, i32) convergent
declare %MC @__clumsy_matrix_load_shared_c(ptr addrspace(3) byref(i32), i32, i32) convergent
declare %MC @__clumsy_matrix_multiply_add(%MA, %MB, %MC) convergent
declare void @__clumsy_matrix_store(ptr addrspace(3) byref(i32), %MC, i32, i32) convergent

; One staged row-major K step. Strides count words: two BF16s or one F32.
define void @__clumsy_spv_bf16_step_words(ptr addrspace(3) %lhs, i32 %a, ptr addrspace(3) %rhs, i32 %b, ptr addrspace(3) %scratch, i32 %dst) convergent alwaysinline {
entry:
  %pa = getelementptr i32, ptr addrspace(3) %lhs, i32 %a
  %pb = getelementptr i32, ptr addrspace(3) %rhs, i32 %b
  %out = getelementptr i32, ptr addrspace(3) %scratch, i32 %dst
  %x = call %MA @__clumsy_matrix_load_shared_a(ptr addrspace(3) %pa, i32 0, i32 8)
  %y = call %MB @__clumsy_matrix_load_shared_b(ptr addrspace(3) %pb, i32 0, i32 8)
  %sum = call %MC @__clumsy_matrix_load_shared_c(ptr addrspace(3) %out, i32 0, i32 16)
  %updated = call %MC @__clumsy_matrix_multiply_add(%MA %x, %MB %y, %MC %sum)
  call void @__clumsy_matrix_store(ptr addrspace(3) %out, %MC %updated, i32 0, i32 16)
  ret void
}

; Row-major activations and column-major weights have the same physical
; pitch, K/2 words. Keep the accumulator opaque across the entire reduction.
define void @__clumsy_spv_bf16_tile_words(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %lhs, i32 %a, target("spirv.VulkanBuffer", [0 x i32], 12, 0) %rhs, i32 %b, ptr addrspace(3) %scratch, i32 %dst, i32 %k) convergent alwaysinline {
entry:
  %pitch = lshr i32 %k, 1
  ; LLVM 23 cannot translate a target-extension zeroinitializer on a phi edge.
  %zero = call %MC @__clumsy_matrix_splat(float 0.0)
  br label %panel
panel:
  %offset = phi i32 [0, %entry], [%next, %panel]
  %sum = phi %MC [%zero, %entry], [%updated, %panel]
  %i = add i32 %a, %offset
  %j = add i32 %b, %offset
  %pa = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %lhs, i32 %i)
  %pb = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_0t.i32(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %rhs, i32 %j)
  %x = call %MA @__clumsy_matrix_load_a(ptr addrspace(11) %pa, i32 0, i32 %pitch)
  %y = call %MB @__clumsy_matrix_load_b(ptr addrspace(11) %pb, i32 1, i32 %pitch)
  %updated = call %MC @__clumsy_matrix_multiply_add(%MA %x, %MB %y, %MC %sum)
  %next = add i32 %offset, 8
  %more = icmp ult i32 %next, %pitch
  br i1 %more, label %panel, label %done
done:
  %out = getelementptr i32, ptr addrspace(3) %scratch, i32 %dst
  call void @__clumsy_matrix_store(ptr addrspace(3) %out, %MC %updated, i32 0, i32 16)
  ret void
}

declare i32 @llvm.spv.subgroup.id()
declare i32 @llvm.spv.num.subgroups()
define i32 @__clumsy_spv_subgroup_id() alwaysinline {
  %v = call i32 @llvm.spv.subgroup.id()
  ret i32 %v
}
define i32 @__clumsy_spv_num_subgroups() alwaysinline {
  %v = call i32 @llvm.spv.num.subgroups()
  ret i32 %v
}

; Subgroup leaves of a record built for native subgroups. A lane addresses a
; peer by its hardware lane, and the ballot holds 32 lanes per word, so the
; Rust side selects the aligned segment that forms its logical subgroup.
; Each leaf carries its intrinsic's convergence, like the barrier above.
declare i32 @llvm.spv.subgroup.local.invocation.id()
declare i32 @llvm.spv.wave.readlane.i32(i32, i32)
declare <4 x i32> @llvm.spv.subgroup.ballot(i1)
define i32 @__clumsy_spv_subgroup_lane() alwaysinline {
  %v = call i32 @llvm.spv.subgroup.local.invocation.id()
  ret i32 %v
}
define i32 @__clumsy_spv_subgroup_shuffle(i32 %value, i32 %source) convergent alwaysinline {
  %v = call i32 @llvm.spv.wave.readlane.i32(i32 %value, i32 %source)
  ret i32 %v
}
define i32 @__clumsy_spv_subgroup_ballot(i32 %predicate, i32 %word) convergent alwaysinline {
  %set = icmp ne i32 %predicate, 0
  %bits = call <4 x i32> @llvm.spv.subgroup.ballot(i1 %set)
  %v = extractelement <4 x i32> %bits, i32 %word
  ret i32 %v
}

; Shader scalar math follows the native target's accuracy and exceptional-value
; behavior. Only approximate-function permission is added; no nnan/ninf or
; reassociation promise is attached to the surrounding shared algorithm.
declare float @llvm.sin.f32(float)
declare float @llvm.cos.f32(float)
declare float @llvm.tanh.f32(float)
declare float @llvm.exp.f32(float)
declare float @llvm.exp2.f32(float)
declare float @llvm.log.f32(float)
declare float @llvm.log2.f32(float)
declare float @llvm.log10.f32(float)
declare float @llvm.sqrt.f32(float)
declare float @llvm.asin.f32(float)
declare float @llvm.pow.f32(float, float)
define float @__clumsy_spv_sin_f32(float %x) alwaysinline {
  %v = call afn float @llvm.sin.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_cos_f32(float %x) alwaysinline {
  %v = call afn float @llvm.cos.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_tanh_f32(float %x) alwaysinline {
  %v = call afn float @llvm.tanh.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_exp_f32(float %x) alwaysinline {
  %v = call afn float @llvm.exp.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_exp2_f32(float %x) alwaysinline {
  %v = call afn float @llvm.exp2.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_log_f32(float %x) alwaysinline {
  %v = call afn float @llvm.log.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_log2_f32(float %x) alwaysinline {
  %v = call afn float @llvm.log2.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_log10_f32(float %x) alwaysinline {
  %v = call afn float @llvm.log10.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_sqrt_f32(float %x) alwaysinline {
  %v = call afn float @llvm.sqrt.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_asin_f32(float %x) alwaysinline {
  %v = call afn float @llvm.asin.f32(float %x)
  ret float %v
}
define float @__clumsy_spv_pow_f32(float %x, float %y) alwaysinline {
  %v = call afn float @llvm.pow.f32(float %x, float %y)
  ret float %v
}
