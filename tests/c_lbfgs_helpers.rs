//! The C helpers match the Rust scale and curvature gate bit for bit.

#![cfg(feature = "capi")]

use std::ffi::CStr;

use ndarray::ArrayView1;
use rgmin::ffi::{
    rgmin_last_error, rgmin_lbfgs_bb2_inverse_scale, rgmin_lbfgs_exclude_nonpositive_block,
    rgmin_lbfgs_pairs_create,
};
use rgmin::{lbfgs_bb2_inverse_scale, lbfgs_exclude_nonpositive_block};

fn cstr(ptr: *const std::ffi::c_char) -> String {
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_c_scale_matches_rust_and_returns_the_fallback_bits() {
    let s = [1.0, 0.0];
    let y = [2.0, 2.0];
    let rust = lbfgs_bb2_inverse_scale(ArrayView1::from(&s), ArrayView1::from(&y), 0.01);
    let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(s.as_ptr(), y.as_ptr(), 2, 0.01) };
    assert_eq!(c.to_bits(), rust.to_bits());
    assert_eq!(c.to_bits(), 0.25f64.to_bits());

    let fallback = f64::from_bits(0x7ff8_0000_0000_0001);
    let cases: &[(&[f64], &[f64])] = &[
        (&[], &[]),
        (&[0.0], &[0.0]),
        (&[1.0], &[-1.0]),
        (&[f64::NAN], &[1.0]),
        (&[f64::INFINITY], &[1.0]),
        (&[f64::NEG_INFINITY], &[1.0]),
        (&[f64::MAX, f64::MAX], &[1.0, 1.0]),
    ];
    for (s, y) in cases {
        let rust = lbfgs_bb2_inverse_scale(ArrayView1::from(s), ArrayView1::from(y), fallback);
        let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(s.as_ptr(), y.as_ptr(), s.len(), fallback) };
        assert_eq!(c.to_bits(), rust.to_bits());
        assert_eq!(c.to_bits(), fallback.to_bits());
    }
    let empty: [f64; 0] = [];
    let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(empty.as_ptr(), empty.as_ptr(), 0, fallback) };
    assert_eq!(c.to_bits(), fallback.to_bits());
    let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(std::ptr::null(), y.as_ptr(), 2, fallback) };
    assert_eq!(c.to_bits(), fallback.to_bits());
    let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(s.as_ptr(), std::ptr::null(), 2, fallback) };
    assert_eq!(c.to_bits(), fallback.to_bits());
    let c = unsafe { rgmin_lbfgs_bb2_inverse_scale(s.as_ptr(), y.as_ptr(), usize::MAX, fallback) };
    assert_eq!(c.to_bits(), fallback.to_bits());
}

#[test]
fn the_c_span_matches_rust_including_alias_nan_and_a_bad_span() {
    let mut s = [1.0, -2.0, 3.0];
    let mut y = [1.0, 1.0, 4.0];
    let mut rust_s = s;
    let mut rust_y = y;
    lbfgs_exclude_nonpositive_block(&mut rust_s, &mut rust_y, 0, 2);
    unsafe { rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), 3, 0, 2) };
    assert_eq!((s, y), (rust_s, rust_y));

    let mut s = [1.0, -3.0];
    unsafe { rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), s.as_mut_ptr(), 2, 0, 2) };
    assert_eq!(s, [1.0, -3.0]);

    let mut overlap = [1.0, -0.5, 2.0];
    unsafe {
        rgmin_lbfgs_exclude_nonpositive_block(
            overlap.as_mut_ptr(),
            overlap.as_mut_ptr().add(1),
            2,
            0,
            2,
        );
    }
    assert_eq!(overlap, [0.0, 0.0, 0.0]);
    let mut kept = [1.0, 2.0, 3.0];
    unsafe {
        rgmin_lbfgs_exclude_nonpositive_block(kept.as_mut_ptr(), kept.as_mut_ptr().add(1), 2, 0, 2);
    }
    assert_eq!(kept, [1.0, 2.0, 3.0]);

    let nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let mut s = [nan, 1.0];
    let mut y = [1.0, 1.0];
    unsafe { rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), 2, 0, 2) };
    assert_eq!(s[0].to_bits(), nan.to_bits());
    assert_eq!(s[1], 1.0);

    let mut s = [1.0, -1.0];
    let mut y = [1.0, 1.0];
    let before = (s, y);
    unsafe {
        rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), 2, 1, 2);
        rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), 2, 0, 0);
        rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), 2, usize::MAX, 1);
        rgmin_lbfgs_exclude_nonpositive_block(std::ptr::null_mut(), y.as_mut_ptr(), 2, 0, 1);
        rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), std::ptr::null_mut(), 2, 0, 1);
    }
    assert_eq!((s, y), before);

    let mut s = [1.0, -1.0];
    let mut y = [1.0, 1.0];
    unsafe {
        rgmin_lbfgs_exclude_nonpositive_block(s.as_mut_ptr(), y.as_mut_ptr(), usize::MAX, 0, 2)
    };
    assert_eq!((s, y), ([0.0, 0.0], [0.0, 0.0]));
}

#[test]
fn the_helpers_leave_an_existing_error_in_place() {
    unsafe {
        let _ = rgmin_lbfgs_pairs_create(0, 4);
    }
    let before = cstr(rgmin_last_error());
    assert!(!before.is_empty());
    let s = [1.0, 0.0];
    let y = [2.0, 2.0];
    let mut span_s = [1.0, -1.0];
    let mut span_y = [1.0, 1.0];
    let scale = unsafe { rgmin_lbfgs_bb2_inverse_scale(s.as_ptr(), y.as_ptr(), 2, 0.01) };
    assert_eq!(scale.to_bits(), 0.25f64.to_bits());
    unsafe {
        rgmin_lbfgs_exclude_nonpositive_block(span_s.as_mut_ptr(), span_y.as_mut_ptr(), 2, 0, 2);
    }
    assert_eq!((span_s, span_y), ([0.0, 0.0], [0.0, 0.0]));
    assert_eq!(cstr(rgmin_last_error()), before);
}
