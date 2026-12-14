//! Check the mapping from logical subgroups to hardware lanes.
//!
//! A record that declares subgroup operations needs each aligned run of
//! [`LANES`] hardware lanes to match consecutive workgroup invocations in
//! order. The hardware subgroup size alone cannot establish that order.
//! Probe both numberings once per workgroup size before selecting such a record.
use crate::{
    artifact::{
        Pipeline,
        Source,
    },
    device::Device,
    dispatch::Dispatch,
    transfer,
};
use anyhow::Result;
use clumsy_compute::DType;
use clumsy_kernels::{
    SHADER_LOGICAL_SUBGROUP_SIZE as LANES,
    backend::{
        BufferSpec,
        Format,
    },
};
use std::rc::Rc;

// One logical subgroup occupies one word of the hardware ballot.
const _: () = assert!(LANES == 32);

/// The workgroups the check runs, so that the order is seen to repeat.
const WORKGROUPS: u32 = 2;
/// The subgroup operations the check itself uses, as `VkSubgroupFeatureFlags`:
/// basic, ballot and shuffle.
const OPERATIONS: u32 = 0b1_1001;

/// SPIR-V 1.4 of the check for one workgroup size. Each invocation stores one
/// in the word of binding 0 that its global index names when all of these
/// hold, and zero otherwise:
///
/// - its subgroup lane and its index in the workgroup agree modulo [`LANES`];
/// - every lane of its logical subgroup runs beside it;
/// - the first lane's invocation index equals its own rounded down to a multiple of [`LANES`].
///
/// Where every invocation of a workgroup stores one, each logical subgroup holds the
/// invocations `LANES * w..LANES * (w + 1)` for some `w`, in lane order,
/// which is what a record's indexing counts on.
fn module(workgroup: u32) -> Vec<u8> {
    // Opcodes, in the order the module uses them.
    const CAPABILITY: u32 = 17;
    const MEMORY_MODEL: u32 = 14;
    const ENTRY_POINT: u32 = 15;
    const EXECUTION_MODE: u32 = 16;
    const DECORATE: u32 = 71;
    const MEMBER_DECORATE: u32 = 72;
    const TYPE_VOID: u32 = 19;
    const TYPE_FUNCTION: u32 = 33;
    const TYPE_INT: u32 = 21;
    const TYPE_BOOL: u32 = 20;
    const TYPE_VECTOR: u32 = 23;
    const TYPE_POINTER: u32 = 32;
    const TYPE_RUNTIME_ARRAY: u32 = 29;
    const TYPE_STRUCT: u32 = 30;
    const VARIABLE: u32 = 59;
    const CONSTANT: u32 = 43;
    const CONSTANT_TRUE: u32 = 41;
    const FUNCTION: u32 = 54;
    const LABEL: u32 = 248;
    const LOAD: u32 = 61;
    const COMPOSITE_EXTRACT: u32 = 81;
    const BITWISE_AND: u32 = 199;
    const I_EQUAL: u32 = 170;
    const BALLOT: u32 = 339;
    const SHIFT_RIGHT_LOGICAL: u32 = 194;
    const VECTOR_EXTRACT_DYNAMIC: u32 = 77;
    const SHUFFLE: u32 = 345;
    const LOGICAL_AND: u32 = 167;
    const SELECT: u32 = 169;
    const ACCESS_CHAIN: u32 = 65;
    const STORE: u32 = 62;
    const RETURN: u32 = 253;
    const FUNCTION_END: u32 = 56;
    // Storage classes, decorations and built-in variables.
    const INPUT: u32 = 1;
    const STORAGE_BUFFER: u32 = 12;
    const BLOCK: u32 = 2;
    const ARRAY_STRIDE: u32 = 6;
    const BUILT_IN: u32 = 11;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    const OFFSET: u32 = 35;
    const GLOBAL_INVOCATION_ID: u32 = 28;
    const LOCAL_INVOCATION_INDEX: u32 = 29;
    const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    // `main`, nul-terminated, as a literal string's words.
    const MAIN: [u32; 2] = [u32::from_le_bytes(*b"main"), 0];

    // Result ids count from one.
    const IDS: usize = 45;
    let [
        void,
        function,
        uint,
        boolean,
        vec3,
        vec4,
        input_vec3,
        input_uint,
        words,
        block,
        block_pointer,
        word_pointer,
        global,
        index,
        lane,
        buffer,
        zero,
        one,
        subgroup,
        shift,
        low,
        high,
        full,
        yes,
        main,
        entry,
        place,
        at,
        local,
        slot,
        slot_lane,
        local_lane,
        aligned,
        ballot,
        ballot_word,
        members,
        whole,
        first,
        leader,
        base,
        led,
        both,
        all,
        value,
        target,
    ]: [u32; IDS] = std::array::from_fn(|id| id as u32 + 1);

    // Magic, version 1.4, no generator, the id bound and the reserved word.
    let mut code = vec![0x0723_0203, 0x0001_0400, 0, IDS as u32 + 1, 0];
    let mut emit = |opcode: u32, operands: &[u32]| {
        code.push(((operands.len() as u32 + 1) << 16) | opcode);
        code.extend_from_slice(operands);
    };
    // Shader, then GroupNonUniform, its ballot and its shuffle.
    for capability in [1, 61, 64, 65] {
        emit(CAPABILITY, &[capability]);
    }
    // Logical addressing, GLSL450 memory.
    emit(MEMORY_MODEL, &[0, 1]);
    // A GLCompute entry whose interface is every global it uses.
    emit(ENTRY_POINT, &[5, main, MAIN[0], MAIN[1], global, index, lane, buffer]);
    // LocalSize.
    emit(EXECUTION_MODE, &[main, 17, workgroup, 1, 1]);
    emit(DECORATE, &[global, BUILT_IN, GLOBAL_INVOCATION_ID]);
    emit(DECORATE, &[index, BUILT_IN, LOCAL_INVOCATION_INDEX]);
    emit(DECORATE, &[lane, BUILT_IN, SUBGROUP_LOCAL_INVOCATION_ID]);
    emit(DECORATE, &[words, ARRAY_STRIDE, 4]);
    emit(DECORATE, &[block, BLOCK]);
    emit(MEMBER_DECORATE, &[block, 0, OFFSET, 0]);
    emit(DECORATE, &[buffer, DESCRIPTOR_SET, 0]);
    emit(DECORATE, &[buffer, BINDING, 0]);
    emit(TYPE_VOID, &[void]);
    emit(TYPE_FUNCTION, &[function, void]);
    emit(TYPE_INT, &[uint, 32, 0]);
    emit(TYPE_BOOL, &[boolean]);
    emit(TYPE_VECTOR, &[vec3, uint, 3]);
    emit(TYPE_VECTOR, &[vec4, uint, 4]);
    emit(TYPE_POINTER, &[input_vec3, INPUT, vec3]);
    emit(TYPE_POINTER, &[input_uint, INPUT, uint]);
    emit(TYPE_RUNTIME_ARRAY, &[words, uint]);
    emit(TYPE_STRUCT, &[block, words]);
    emit(TYPE_POINTER, &[block_pointer, STORAGE_BUFFER, block]);
    emit(TYPE_POINTER, &[word_pointer, STORAGE_BUFFER, uint]);
    emit(VARIABLE, &[input_vec3, global, INPUT]);
    emit(VARIABLE, &[input_uint, index, INPUT]);
    emit(VARIABLE, &[input_uint, lane, INPUT]);
    emit(VARIABLE, &[block_pointer, buffer, STORAGE_BUFFER]);
    for (constant, value) in [
        (zero, 0),
        (one, 1),
        // The Subgroup scope.
        (subgroup, 3),
        (shift, LANES.trailing_zeros()),
        (low, LANES - 1),
        (high, !(LANES - 1)),
        (full, u32::MAX),
    ] {
        emit(CONSTANT, &[uint, constant, value]);
    }
    emit(CONSTANT_TRUE, &[boolean, yes]);
    emit(FUNCTION, &[void, main, 0, function]);
    emit(LABEL, &[entry]);
    emit(LOAD, &[vec3, place, global]);
    emit(COMPOSITE_EXTRACT, &[uint, at, place, 0]);
    emit(LOAD, &[uint, local, index]);
    emit(LOAD, &[uint, slot, lane]);
    // The lane and the index agree within a logical subgroup.
    emit(BITWISE_AND, &[uint, slot_lane, slot, low]);
    emit(BITWISE_AND, &[uint, local_lane, local, low]);
    emit(I_EQUAL, &[boolean, aligned, slot_lane, local_lane]);
    // The logical subgroup's word of the ballot is full.
    emit(BALLOT, &[vec4, ballot, subgroup, yes]);
    emit(SHIFT_RIGHT_LOGICAL, &[uint, ballot_word, slot, shift]);
    emit(VECTOR_EXTRACT_DYNAMIC, &[uint, members, ballot, ballot_word]);
    emit(I_EQUAL, &[boolean, whole, members, full]);
    // The leader holds the first invocation index of this aligned group.
    emit(BITWISE_AND, &[uint, first, slot, high]);
    emit(SHUFFLE, &[uint, leader, subgroup, local, first]);
    emit(BITWISE_AND, &[uint, base, local, high]);
    emit(I_EQUAL, &[boolean, led, leader, base]);
    emit(LOGICAL_AND, &[boolean, both, aligned, whole]);
    emit(LOGICAL_AND, &[boolean, all, both, led]);
    emit(SELECT, &[uint, value, all, one, zero]);
    emit(ACCESS_CHAIN, &[word_pointer, target, buffer, zero, at]);
    emit(STORE, &[target, value]);
    emit(RETURN, &[]);
    emit(FUNCTION_END, &[]);
    code.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Run the check on `device` and see whether every invocation passed.
async fn check(device: &Rc<Device>, workgroup: u32) -> Result<bool> {
    let pipeline = Pipeline::create(
        device,
        "clumsy_wgpu_subgroup_order",
        Source::Spirv(&module(workgroup)),
        workgroup,
        &[true],
    )
    .await?;
    let invocations = u64::from(workgroup) * u64::from(WORKGROUPS);
    let bytes = usize::try_from(invocations * 4)?;
    let seen = Rc::new(
        device
            .allocate(BufferSpec::new(Format::Dense(DType::U32), bytes, 4)?)
            .await?,
    );
    // The check reads no packet, and a binding cannot be empty.
    Dispatch::new(device, Rc::new(pipeline), &[&seen.raw], &[0; 4], invocations)
        .await?
        .run(device)?;
    // SAFETY: the buffer is this function's alone, WGPU zeroed it before the
    // dispatch, and nothing else reads or writes it.
    let seen = unsafe { transfer::read(device.clone(), seen, 0..bytes) }.await?;
    Ok(seen
        .as_chunks::<4>()
        .0
        .iter()
        .all(|word| u32::from_le_bytes(*word) == 1))
}

/// Whether `device` runs a workgroup of `workgroup` invocations as whole
/// logical subgroups in invocation order. A device is checked once per size, and
/// only where its compute shaders have the operations the check uses and its
/// hardware subgroups hold whole logical subgroups.
pub(crate) async fn ordered(device: &Rc<Device>, workgroup: u32) -> Result<bool> {
    if let Some(known) = device.subgroup_order(workgroup) {
        return Ok(known);
    }
    let subgroups = device.grants.subgroups;
    let ordered = subgroups.operations & OPERATIONS == OPERATIONS
        && subgroups.hold_logical_subgroups()
        && check(device, workgroup).await?;
    device.note_subgroup_order(workgroup, ordered);
    Ok(ordered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_check_is_whole_instructions_for_the_workgroup_it_names() {
        for workgroup in [32, 64, 256] {
            let bytes = module(workgroup);
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            assert_eq!(bytes.len(), words.len() * 4);
            assert_eq!(words[..3], [0x0723_0203, 0x0001_0400, 0]);
            let (mut at, mut sizes, mut highest) = (5, Vec::new(), 0);
            while at < words.len() {
                let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                assert!(count > 0 && at + count <= words.len(), "instruction at word {at}");
                match opcode {
                    // OpExecutionMode, and the instructions that only define a result.
                    16 => sizes.push(words[at + 2..at + count].to_vec()),
                    19..=33 | 248 => highest = highest.max(words[at + 1]),
                    _ => {}
                }
                at += count;
            }
            // LocalSize of one row.
            assert_eq!(sizes, [[17, workgroup, 1, 1]]);
            assert!(highest < words[3], "an id reaches the bound {}", words[3]);
        }
    }
}
