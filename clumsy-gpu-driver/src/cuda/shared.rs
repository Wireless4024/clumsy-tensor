//! Device memory another process on this host can map: made by `cuMemCreate`, named by a file
//! descriptor, and mapped by each process into an address range it reserved.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html>
//!
//! A mapping keeps its memory, so each side releases its allocation handle as soon as the
//! mapping stands and neither has to outlive the other.
use super::{
    Native,
    check,
    sys,
};
use crate::{
    Error,
    Result,
    backend::Loan,
};
use core::ffi::{
    c_int,
    c_void,
};
use std::os::fd::{
    AsFd,
    AsRawFd,
    BorrowedFd,
    FromRawFd,
    OwnedFd,
};

const DESCRIPTOR: sys::CUmemAllocationHandleType =
    sys::CUmemAllocationHandleType_enum_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

fn location(d: &Native) -> sys::CUmemLocation {
    sys::CUmemLocation {
        type_: sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE,
        __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: d.ordinal },
    }
}

/// Reserve an address range, map all of `handle` into it and let this device read and write it.
/// The driver refuses the access when this device cannot reach the card that holds the memory.
unsafe fn map(d: &Native, handle: sys::CUmemGenericAllocationHandle, bytes: usize) -> Result<u64> {
    let mut base = 0;
    let access = sys::CUmemAccessDesc {
        location: location(d),
        flags: sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    unsafe {
        check(d.api.cuMemAddressReserve(&mut base, bytes, 0, 0, 0))?;
        if let Err(error) = check(d.api.cuMemMap(base, bytes, 0, handle, 0)) {
            let _ = d.api.cuMemAddressFree(base, bytes);
            return Err(error);
        }
        if let Err(error) = check(d.api.cuMemSetAccess(base, bytes, &access, 1)) {
            let _ = unshare(d, base, bytes);
            return Err(error);
        }
    }
    Ok(base)
}

/// # Safety
/// The device is current.
pub(super) unsafe fn lend(d: &Native, bytes: usize) -> Result<Loan> {
    // SAFETY: every field is an integer, a byte or a null pointer, for which zero is valid.
    let mut property: sys::CUmemAllocationProp = unsafe { core::mem::zeroed() };
    property.type_ = sys::CUmemAllocationType_enum_CU_MEM_ALLOCATION_TYPE_PINNED;
    property.requestedHandleTypes = DESCRIPTOR;
    property.location = location(d);
    let mut granularity = 0;
    unsafe {
        check(d.api.cuMemGetAllocationGranularity(
            &mut granularity,
            &property,
            sys::CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        ))?;
    }
    let bytes = (granularity != 0)
        .then(|| bytes.checked_next_multiple_of(granularity))
        .flatten()
        .ok_or(Error::Invalid(
            "shared device extent cannot be rounded to the card's granularity",
        ))?;
    let mut handle = 0;
    unsafe {
        check(d.api.cuMemCreate(&mut handle, bytes, &property, 0))?;
    }
    let exported = unsafe { map(d, handle, bytes) }.and_then(|base| {
        let mut descriptor: c_int = -1;
        let exported = unsafe {
            check(
                d.api
                    .cuMemExportToShareableHandle((&raw mut descriptor).cast(), handle, DESCRIPTOR, 0),
            )
        };
        match exported {
            // SAFETY: the driver returned a fresh descriptor that this process owns.
            Ok(()) => Ok((base, unsafe { OwnedFd::from_raw_fd(descriptor) })),
            Err(error) => {
                let _ = unsafe { unshare(d, base, bytes) };
                Err(error)
            }
        }
    });
    let released = unsafe { check(d.api.cuMemRelease(handle)) };
    let (base, descriptor) = exported?;
    if let Err(error) = released {
        let _ = unsafe { unshare(d, base, bytes) };
        return Err(error);
    }
    Ok(Loan {
        base,
        bytes,
        mapping: Some(0),
        descriptor,
        offset: 0,
    })
}

/// # Safety
/// The device is current and `descriptor` names `bytes` of memory that `lend` made.
pub(super) unsafe fn borrow(d: &Native, descriptor: BorrowedFd<'_>, offset: u64, bytes: usize) -> Result<(u64, u64)> {
    if offset != 0 {
        return Err(Error::Invalid("a CUDA descriptor names a whole shared allocation"));
    }
    let mut handle = 0;
    // The driver takes the descriptor's number in place of a pointer and leaves it open.
    // Number zero would read as a null pointer, so a duplicate with another number stands in.
    let duplicate;
    let descriptor = if descriptor.as_raw_fd() == 0 {
        duplicate = descriptor
            .try_clone_to_owned()
            .map_err(|_| Error::Invalid("the shared memory descriptor could not be duplicated"))?;
        duplicate.as_fd()
    } else {
        descriptor
    };
    let number = descriptor.as_raw_fd() as usize as *mut c_void;
    unsafe {
        check(d.api.cuMemImportFromShareableHandle(&mut handle, number, DESCRIPTOR))?;
    }
    let mapped = unsafe { map(d, handle, bytes) };
    let released = unsafe { check(d.api.cuMemRelease(handle)) };
    let base = mapped?;
    if let Err(error) = released {
        let _ = unsafe { unshare(d, base, bytes) };
        return Err(error);
    }
    Ok((base, 0))
}

/// # Safety
/// `base` is a mapping of `bytes` that `lend` or `borrow` returned, with no work left on it.
pub(super) unsafe fn unshare(d: &Native, base: u64, bytes: usize) -> Result<()> {
    unsafe {
        check(d.api.cuMemUnmap(base, bytes))?;
        check(d.api.cuMemAddressFree(base, bytes))
    }
}

pub(super) fn card(d: &Native) -> Result<[u8; 16]> {
    let mut uuid = sys::CUuuid { bytes: [0; 16] };
    unsafe {
        check(d.api.cuDeviceGetUuid_v2(&mut uuid, d.ordinal))?;
    }
    Ok(uuid.bytes.map(|byte| byte as u8))
}
