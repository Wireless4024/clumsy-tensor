//! Synchronous copies between logical shader memory views.
//! The caller supplies the same disjoint, aligned extents as native cp_async.
//! Logical resources have no numeric address to validate or prefetch.
use super::{
    Memory,
    Writable,
};

#[inline(always)]
unsafe fn copy_words<T, S: Memory<T>, D: Memory<T, Access: Writable>>(
    source: &S,
    destination: &D,
    bytes: usize,
    valid_bytes: usize,
) {
    assert!(
        bytes.is_multiple_of(4) && valid_bytes <= bytes,
        "invalid copy extent/prefix"
    );
    let complete = valid_bytes / 4;
    let tail = valid_bytes % 4;
    for word in 0..bytes / 4 {
        let value = if word < complete {
            unsafe { source.cast::<u32>().offset_elements(word).load::<u32>() }
        } else if word == complete && tail != 0 {
            // Copy only the logical prefix and never read old destination
            // contents. Shader byte loads still read their initialized,
            // readable containing source word before extracting the byte.
            let mut value = 0u32;
            for byte in 0..tail {
                value |= u32::from(unsafe { source.cast::<u8>().offset_elements(word * 4 + byte).load::<u8>() })
                    << (byte * 8);
            }
            value
        } else {
            0
        };
        unsafe { destination.cast::<u32>().offset_elements(word).store(value) };
    }
}

#[cfg(clumsy_spirv)]
mod transports {
    use super::copy_words;
    use crate::memory::{
        Access,
        AsyncCopyTarget,
        Global,
        L2Prefetch,
        Writable,
    };

    impl<T, A: Access> AsyncCopyTarget<Global<T, A>> for *mut T {
        #[inline(always)]
        unsafe fn copy(source: &Global<T, A>, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
            unsafe { copy_words(source, destination, bytes, valid_bytes) };
        }
    }
    impl<T, A: Access, B: Writable> AsyncCopyTarget<Global<T, A>> for Global<T, B> {
        #[inline(always)]
        unsafe fn copy(source: &Global<T, A>, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
            unsafe { copy_words(source, destination, bytes, valid_bytes) };
        }
    }
    macro_rules! native_copy {
        ($source:ty) => {
            impl<T> AsyncCopyTarget<$source> for *mut T {
                #[inline(always)]
                unsafe fn copy(source: &$source, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
                    unsafe { copy_words(source, destination, bytes, valid_bytes) };
                }
            }
            impl<T, A: Writable> AsyncCopyTarget<$source> for Global<T, A> {
                #[inline(always)]
                unsafe fn copy(source: &$source, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
                    unsafe { copy_words(source, destination, bytes, valid_bytes) };
                }
            }
        };
    }
    native_copy!(*const T);
    native_copy!(*mut T);
}

#[cfg(test)]
mod tests {
    use super::copy_words;
    use crate::memory::{
        Global,
        Memory,
    };
    use core::mem::MaybeUninit;

    #[repr(align(16))]
    struct Aligned<T>(T);

    #[test]
    fn exact_prefix_initializes_whole_words_and_preserves_guards() {
        for bytes in [4, 8, 12, 16, 20, 28, 32, 48, 64] {
            for valid in 0..=bytes {
                let mut input = Aligned([MaybeUninit::<u8>::uninit(); 64]);
                for i in 0..valid {
                    input.0[i].write((i * 13 + 7) as u8);
                }
                let mut output = Aligned([MaybeUninit::<u8>::uninit(); 96]);
                for i in 0..96 {
                    if !(16..16 + bytes).contains(&i) {
                        output.0[i].write(0xa5);
                    }
                }
                let source = Global::new(input.0.as_ptr().cast::<u8>());
                let destination = Global::new_mut(output.0.as_mut_ptr().cast::<u8>()).offset_elements(16);
                // Only the source prefix and destination guards are initialized.
                // The word copy must initialize every byte in its destination.
                unsafe { copy_words(&source, &destination, bytes, valid) };
                for i in 0..96 {
                    let expected = if (16..16 + valid).contains(&i) {
                        ((i - 16) * 13 + 7) as u8
                    } else if (16..16 + bytes).contains(&i) {
                        0
                    } else {
                        0xa5
                    };
                    assert_eq!(
                        unsafe { output.0[i].assume_init() },
                        expected,
                        "bytes={bytes} valid={valid} at={i}"
                    );
                }
            }
        }
        let absent = Global::new(core::ptr::without_provenance::<u8>(usize::MAX));
        let mut output = Aligned([MaybeUninit::<u32>::uninit(); 4]);
        let destination = Global::new_mut(output.0.as_mut_ptr().cast::<u8>());
        unsafe {
            copy_words(&absent, &destination, 16, 0);
            copy_words(&absent, &Global::new_mut(core::ptr::null_mut::<u8>()), 0, 0);
        }
        assert!(output.0.into_iter().all(|word| unsafe { word.assume_init() } == 0));
    }
}
