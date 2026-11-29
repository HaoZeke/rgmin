//! Barzilai-Borwein BB2 scale and a curvature-span gate for L-BFGS.
//!
//! [`lbfgs_bb2_inverse_scale`] is `(s · y) / (y · y)` when that quotient
//! is finite and positive, and the caller's fallback otherwise.
//! [`lbfgs_exclude_nonpositive_block`] zeros one span of a pair when the
//! index-order dot of that span is finite and not positive. Both products
//! are [`crate::vecops::dot_ordered`]. A host passes the scale to
//! [`crate::lbfgs_direction`] as [`crate::LbfgsH0::Scale`].
//!
//! Barzilai and Borwein, *Two-Point Step Size Gradient Methods*,
//! <https://doi.org/10.1093/imanum/8.1.141>.

#![deny(missing_docs)]

use ndarray::ArrayView1;

/// Barzilai-Borwein BB2 inverse-Hessian scale `(s · y) / (y · y)`.
///
/// Returns the quotient when `s` and `y` have the same positive length,
/// `s · y` is finite and positive, `y · y` is finite and positive, and
/// the quotient is finite and positive. Every other case returns
/// `fallback`, including an empty pair and unequal lengths.
///
/// The products are [`crate::vecops::dot_ordered`], summed from the
/// first index upward. [`crate::lbfgs_direction`] takes the result as
/// [`crate::LbfgsH0::Scale`].
///
/// ```
/// use ndarray::array;
/// use rgmin::lbfgs_bb2_inverse_scale;
///
/// let s = array![1.0, 0.0];
/// let y = array![2.0, 2.0];
/// assert_eq!(lbfgs_bb2_inverse_scale(s.view(), y.view(), 0.01), 0.25);
/// assert_eq!(
///     lbfgs_bb2_inverse_scale(array![1.0].view(), array![-1.0].view(), 0.01),
///     0.01
/// );
/// ```
pub fn lbfgs_bb2_inverse_scale(
    s: ArrayView1<'_, f64>,
    y: ArrayView1<'_, f64>,
    fallback: f64,
) -> f64 {
    if s.len() != y.len() || s.is_empty() {
        return fallback;
    }
    let sy = crate::vecops::dot_ordered(s, y);
    let yy = crate::vecops::dot_ordered(y, y);
    if !(sy.is_finite() && sy > 0.0 && yy.is_finite() && yy > 0.0) {
        return fallback;
    }
    let scale = sy / yy;
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        fallback
    }
}

/// Zero the span of an L-BFGS pair whose curvature is not positive.
///
/// `s` and `y` are the full vectors. When they have the same length,
/// `length` is positive, and `offset + length` fits in that length, let
/// `c` be the index-order dot of the span. When `c` is finite and
/// `c <= 0`, both spans are set to `0`. Every other argument combination
/// leaves both slices as passed.
///
/// The product is [`crate::vecops::dot_ordered`].
///
/// ```
/// use rgmin::lbfgs_exclude_nonpositive_block;
///
/// let mut s = [1.0, -2.0, 3.0];
/// let mut y = [1.0, 1.0, 4.0];
/// lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
/// assert_eq!(s, [0.0, 0.0, 3.0]);
/// assert_eq!(y, [0.0, 0.0, 4.0]);
/// ```
pub fn lbfgs_exclude_nonpositive_block(s: &mut [f64], y: &mut [f64], offset: usize, length: usize) {
    if s.len() != y.len() || length == 0 {
        return;
    }
    let Some(end) = offset.checked_add(length) else {
        return;
    };
    if end > s.len() {
        return;
    }
    let c = crate::vecops::dot_ordered(
        ArrayView1::from(&s[offset..end]),
        ArrayView1::from(&y[offset..end]),
    );
    if c.is_finite() && c <= 0.0 {
        s[offset..end].fill(0.0);
        y[offset..end].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    use crate::lbfgs::{Lbfgs, LbfgsH0, lbfgs_direction};

    fn pow2(exp: i32) -> f64 {
        assert!((-1022..=1023).contains(&exp));
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    fn scale(s: &[f64], y: &[f64], fallback: f64) -> f64 {
        lbfgs_bb2_inverse_scale(ArrayView1::from(s), ArrayView1::from(y), fallback)
    }

    #[test]
    fn a_positive_quotient_is_the_scale() {
        assert_eq!(scale(&[1.0, 0.0], &[2.0, 2.0], 0.01), 0.25);
        assert_eq!(scale(&[2.0, 0.0], &[1.0, 1.0], 0.01), 1.0);
        let tiny = f64::from_bits(1);
        assert_eq!(scale(&[tiny], &[1.0], 0.01).to_bits(), tiny.to_bits());
    }

    #[test]
    fn empty_zero_negative_and_unequal_lengths_return_the_fallback() {
        let fallback = f64::from_bits(0x8000_0000_0000_0000); // -0.0
        assert_eq!(scale(&[], &[], fallback).to_bits(), fallback.to_bits());
        assert_eq!(
            scale(&[0.0, 0.0], &[0.0, 0.0], fallback).to_bits(),
            fallback.to_bits()
        );
        assert_eq!(
            scale(&[1.0], &[-2.0], fallback).to_bits(),
            fallback.to_bits()
        );
        assert_eq!(
            scale(&[1.0, -1.0], &[1.0, 1.0], fallback).to_bits(),
            fallback.to_bits()
        );
        assert_eq!(
            scale(&[1.0], &[1.0, 2.0], fallback).to_bits(),
            fallback.to_bits()
        );
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        assert_eq!(scale(&[0.0], &[0.0], nan).to_bits(), nan.to_bits());
        assert_eq!(scale(&[1.0], &[2.0], nan).to_bits(), 0.5f64.to_bits());
    }

    #[test]
    fn nan_infinity_and_an_overflowing_quotient_return_the_fallback() {
        let fallback = 0.25;
        let nan = f64::NAN;
        assert_eq!(scale(&[1.0, nan], &[1.0, 1.0], fallback), fallback);
        assert_eq!(scale(&[1.0], &[nan], fallback), fallback);
        assert_eq!(scale(&[f64::INFINITY], &[1.0], fallback), fallback);
        assert_eq!(scale(&[1.0], &[f64::INFINITY], fallback), fallback);
        assert_eq!(scale(&[f64::NEG_INFINITY], &[1.0], fallback), fallback);
        assert_eq!(
            scale(&[f64::MAX, f64::MAX], &[1.0, 1.0], fallback),
            fallback
        );

        let s = [pow2(1000)];
        let y = [pow2(-100)];
        let sy = crate::vecops::dot_ordered(ArrayView1::from(&s), ArrayView1::from(&y));
        let yy = crate::vecops::dot_ordered(ArrayView1::from(&y), ArrayView1::from(&y));
        assert!(sy.is_finite() && sy > 0.0 && yy.is_finite() && yy > 0.0);
        assert!(!(sy / yy).is_finite());
        assert_eq!(scale(&s, &y, fallback).to_bits(), fallback.to_bits());

        let s = [pow2(-900)];
        let y = [pow2(200)];
        let sy = crate::vecops::dot_ordered(ArrayView1::from(&s), ArrayView1::from(&y));
        let yy = crate::vecops::dot_ordered(ArrayView1::from(&y), ArrayView1::from(&y));
        assert!(sy.is_finite() && sy > 0.0 && yy.is_finite() && yy > 0.0);
        assert_eq!(sy / yy, 0.0);
        assert_eq!(scale(&s, &y, fallback).to_bits(), fallback.to_bits());
        assert_eq!(
            scale(&[1.0, 0.0], &[2.0, 2.0], fallback).to_bits(),
            0.25f64.to_bits()
        );
    }

    #[test]
    fn a_nonpositive_span_is_zeroed_and_every_other_span_is_kept() {
        let mut s = [1.0, -2.0, 3.0];
        let mut y = [1.0, 1.0, 4.0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
        assert_eq!((s, y), ([0.0, 0.0, 3.0], [0.0, 0.0, 4.0]));

        let mut s = [1.0, -1.0, 5.0];
        let mut y = [1.0, 1.0, 1.0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
        assert_eq!((s, y), ([0.0, 0.0, 5.0], [0.0, 0.0, 1.0]));

        let mut s = [1.0, 2.0, 3.0];
        let mut y = [4.0, 5.0, 6.0];
        let kept = (s, y);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 3);
        assert_eq!((s, y), kept);

        let mut s = [-0.0, 4.0];
        let mut y = [1.0, 5.0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 1);
        assert_eq!(s[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(y[0].to_bits(), 0.0f64.to_bits());
        assert_eq!((s[1], y[1]), (4.0, 5.0));
    }

    #[test]
    fn nan_infinity_and_a_bad_span_leave_both_vectors() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        let mut s = [nan, 1.0, -3.0];
        let mut y = [1.0, 1.0, 1.0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
        assert_eq!(s[0].to_bits(), nan.to_bits());
        assert_eq!(s[1], 1.0);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 1, 2);
        assert_eq!(s[0].to_bits(), nan.to_bits());
        assert_eq!((s[1], s[2]), (0.0, 0.0));
        assert_eq!((y[1], y[2]), (0.0, 0.0));

        let mut s = [f64::INFINITY, -1.0];
        let mut y = [1.0, 1.0];
        let before = (s, y);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
        assert_eq!((s, y), before);
        let mut s = [f64::NEG_INFINITY];
        let mut y = [1.0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 1);
        assert_eq!(s[0], f64::NEG_INFINITY);

        let mut s = [f64::MAX, f64::MAX];
        let mut y = [-1.0, -1.0];
        let before = (s, y);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 2);
        assert_eq!((s, y), before);

        let mut s = [1.0, -1.0, 3.0];
        let mut y = [1.0, 1.0, 1.0];
        let before = (s, y);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 2, 2);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 0);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, usize::MAX, 1);
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 1, usize::MAX);
        assert_eq!((s, y), before);

        let mut s = [1.0, -1.0];
        let mut y = [1.0];
        let before_s = s;
        let before_y = y[0];
        lbfgs_exclude_nonpositive_block(&mut s, &mut y, 0, 1);
        assert_eq!(s, before_s);
        assert_eq!(y[0], before_y);
    }

    /// A positive finite pair stores `s·y` and `y·y`. The session
    /// two-loop multiplies by that quotient. For this pair the quotient
    /// is the BB2 scale, so the session direction matches
    /// [`Lbfgs::two_loop_h0`] and [`lbfgs_direction`] with that scale,
    /// bit for bit. Both run the same two-loop.
    #[test]
    fn a_positive_pair_scale_matches_the_session_two_loop() {
        let s = array![1.0, 2.0];
        let y = array![3.0, 4.0];
        let scale = lbfgs_bb2_inverse_scale(s.view(), y.view(), 0.01);
        assert_eq!(scale.to_bits(), (11.0_f64 / 25.0).to_bits());
        let mut solver = Lbfgs::with_capacity(4);
        assert!(solver.push(s.clone(), y.clone()));
        let g = array![0.5, -1.25];
        let session = solver.two_loop(g.view());
        let with_scale = solver.two_loop_h0(g.view(), LbfgsH0::Scale(scale)).unwrap();
        let from_direction =
            lbfgs_direction(g.view(), &[s.view()], &[y.view()], LbfgsH0::Scale(scale)).unwrap();
        let bits = |v: &ndarray::Array1<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&session), bits(&with_scale));
        assert_eq!(bits(&session), bits(&from_direction));
    }
}
