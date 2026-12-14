use clumsy_compute::{
    Packed,
    Simd128,
    Simd256,
    Simd512,
    swar::*,
};
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}
fn signed(code: u64, bits: u32) -> i16 {
    let sign = 1i16 << (bits - 1);
    ((code as i16) ^ sign) - sign
}

#[test]
fn independent_lane_math_cannot_leak_carries_or_change_width() {
    let mut state = 0x57ca_4431_e933_bdd5u64;
    macro_rules! check {($name:ident,$back:ty,$bits:literal,$lanes:literal)=>{
        for _ in 0..10000 {
            let a=next(&mut state) as $back;let b=next(&mut state) as $back;
            let x=$name::from_bits(a);let y=$name::from_bits(b);
            let mut add=0 as $back;let mut sub=0 as $back;let mask=(1 as $back<<$bits)-1;
            for lane in 0..$lanes {
                let l=(a>>(lane*$bits))&mask;let r=(b>>(lane*$bits))&mask;
                add|=(l.wrapping_add(r)&mask)<<(lane*$bits);
                sub|=(l.wrapping_sub(r)&mask)<<(lane*$bits);
            }
            assert_eq!((x+y).to_bits(),add);assert_eq!((x-y).to_bits(),sub);
            assert_eq!((x&y).to_bits(),a&b);assert_eq!((x|y).to_bits(),a|b);
            assert_eq!((x^y).to_bits(),a^b);assert_eq!((!x).to_bits(),!a);
            assert_eq!($name::from_lanes(x.lanes()).to_bits(),a);
        }
    };}
    check!(I2x16, u32, 2, 16);
    check!(U2x16, u32, 2, 16);
    check!(I4x8, u32, 4, 8);
    check!(U4x8, u32, 4, 8);
    check!(I4x16, u64, 4, 16);
    check!(U4x16, u64, 4, 16);
    check!(I8x8, u64, 8, 8);
    check!(U8x8, u64, 8, 8);
    for a in 0..16u32 {
        for b in 0..16u32 {
            let x = I4x8::from_bits(a * 0x1111_1111);
            let y = I4x8::from_bits(b * 0x1111_1111);
            assert_eq!((x * y).lanes(), [(signed(a as u64, 4) * signed(b as u64, 4)) as i8; 8]);
            assert_eq!(
                (x * U4x8::splat(b as u8)).lanes(),
                [(signed(a as u64, 4) * b as i16) as i8; 8]
            );
            assert_eq!(
                (U4x8::splat(a as u8) * U4x8::splat(b as u8)).lanes(),
                [(a * b) as u8; 8]
            );
        }
    }
    for _ in 0..10000 {
        let a = next(&mut state) as u32;
        let b = next(&mut state) as u32;
        let si = (I2x16::from_bits(a) * I2x16::from_bits(b)).lanes();
        let ui = (U2x16::from_bits(a) * U2x16::from_bits(b)).lanes();
        let mixed = (I2x16::from_bits(a) * U2x16::from_bits(b)).lanes();
        for i in 0..16 {
            let x = (a >> (2 * i)) & 3;
            let y = (b >> (2 * i)) & 3;
            assert_eq!(si[i], (signed(x as u64, 2) * signed(y as u64, 2)) as i8);
            assert_eq!(ui[i], (x * y) as u8);
            assert_eq!(mixed[i], (signed(x as u64, 2) * y as i16) as i8);
        }
    }
    assert_eq!(size_of::<I2x16>(), 4);
    assert_eq!(size_of::<I4x16>(), 8);
    assert_eq!(size_of::<I4x8>(), 4);
    assert_eq!(size_of::<I8x8>(), 8);
    assert!(std::panic::catch_unwind(|| I2x16::splat(2)).is_err());
    assert!(std::panic::catch_unwind(|| U4x8::splat(16)).is_err());
    macro_rules! packet {
        ($packet:ident) => {
            let value = $packet::<I4x8>::splat(I4x8::splat(7));
            for word in (value + value).into_buffer() {
                assert_eq!(word.lanes(), [-2; 8]);
            }
        };
    }
    packet!(Simd128);
    packet!(Simd256);
    packet!(Simd512);
    assert_eq!(I4x8::splat(3).map_lanes(|v| v - 1).lanes(), [2; 8]);
}
