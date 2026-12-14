use clumsy_compute::{
    Layout,
    RawTensorCollection,
    memory::{
        Global,
        ReadOnly,
        ReadWrite,
    },
};

#[test]
fn typed_tuple_expands_six_borrowed_axes_and_independent_strides() {
    let dims = [2u32; 6];
    let sa = [1u32, 3, 9, 27, 81, 243];
    let sb = [0u32, 0, 0, 0, 0, 1];
    let a: Vec<u32> = (0..365).collect();
    let b = [7u32, 11];
    let mut output = [999u64; 66];
    let collection = RawTensorCollection::new(
        64,
        (6, &dims),
        (
            (Global::new(a.as_ptr()), (6, &sa)),
            (Global::new(b.as_ptr()), (6, &sb)),
            (Global::new_mut(output.as_mut_ptr().wrapping_add(1)), ()),
        ),
    );
    let (lhs, rhs, out) = collection.get();
    let _: &Global<u32, ReadOnly> = lhs.memory();
    let _: &Global<u64, ReadWrite> = out.memory();
    assert!(core::ptr::eq(lhs.layout().1.1, &dims));
    assert!(core::ptr::eq(rhs.layout().1.1, &dims));
    assert_eq!((lhs.layout().rank(), rhs.layout().rank(), out.numel()), (6, 6, 64));
    for axis in 0..6 {
        assert_eq!(lhs.layout().dim(axis), 2);
        assert_eq!(lhs.layout().stride(axis), sa[axis] as usize);
        assert_eq!(rhs.layout().stride(axis), sb[axis] as usize);
    }
    unsafe {
        lhs.map2_scalar(&rhs, &out, |x, y| u64::from(x) * u64::from(y));
    }
    for index in 0..64 {
        let offset: usize = (0..6).map(|axis| ((index >> (5 - axis)) & 1) * sa[axis] as usize).sum();
        assert_eq!(output[index + 1], u64::from(a[offset]) * u64::from(b[index & 1]));
    }
    assert_eq!((output[0], output[65]), (999, 999));
}

#[test]
fn external_wide_axes_and_mixed_element_types_survive_expansion() {
    let dims = [1u64, 1, 1, 1, 1, 1, 2];
    let mut strides = [0u64; 7];
    strides[6] = 1;
    if usize::BITS > 32 {
        strides[0] = u64::from(u32::MAX) + 1;
    }
    let input = [11u32, 13];
    let mut output = [0u64; 2];
    let collection = RawTensorCollection::new(
        2,
        dims.as_slice(),
        (
            (Global::new(input.as_ptr()), strides.as_slice()),
            (Global::new_mut(output.as_mut_ptr()), ()),
        ),
    );
    let (source, destination) = collection.get();
    assert_eq!(source.layout().rank(), 7);
    assert_eq!(source.layout().stride(0), strides[0] as usize);
    assert!(core::ptr::eq(source.layout().1, dims.as_slice()));
    unsafe {
        source.map_scalar(&destination, u64::from);
    }
    assert_eq!(output, [11, 13]);
}

#[test]
fn one_tuple_scalar_and_empty_domains_need_no_special_memory() {
    let value = 17u32;
    let (scalar,) = RawTensorCollection::new(1, [], ((Global::new(&value), []),)).get();
    assert_eq!((scalar.layout().rank(), scalar.numel()), (0, 1));
    assert_eq!(unsafe { scalar.read(0) }, 17);
    let (empty,) = RawTensorCollection::new(
        0,
        [0],
        ((Global::<u32, ReadWrite>::new_mut(core::ptr::null_mut()), ()),),
    )
    .get();
    unsafe {
        empty.fill(1);
    }
    assert!(empty.is_empty());
}
