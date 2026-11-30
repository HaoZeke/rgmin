use ndarray::{Array1, Array2};

/// The 0.9.0 signature returns nothing. A refused pair leaves `b` untouched,
/// and the checked form reports whether a stored bit changed.
#[test]
fn bfgs_hessian_update_keeps_the_0_9_0_signature() {
    let _: fn(&mut Array2<f64>, &Array1<f64>, &Array1<f64>) = rgmin::bfgs_hessian_update;

    let mut refused = Array2::<f64>::eye(2);
    let saved: Vec<u64> = refused.iter().map(|value| value.to_bits()).collect();
    let s = Array1::from_vec(vec![1.0, 0.0]);
    let y = Array1::from_vec(vec![1e-12, 0.0]);
    rgmin::bfgs_hessian_update(&mut refused, &s, &y);
    assert_eq!(
        refused
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        saved
    );
    let mut again = Array2::<f64>::eye(2);
    assert!(!rgmin::bfgs_hessian_update_checked(&mut again, &s, &y));
    assert_eq!(
        again
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        saved
    );

    let mut applied = Array2::<f64>::eye(2);
    let before: Vec<u64> = applied.iter().map(|value| value.to_bits()).collect();
    let step = Array1::from_vec(vec![1.0, 0.25]);
    let gradient = Array1::from_vec(vec![1.2, 0.4]);
    assert!(rgmin::bfgs_hessian_update_checked(
        &mut applied,
        &step,
        &gradient
    ));
    let after: Vec<u64> = applied.iter().map(|value| value.to_bits()).collect();
    assert_ne!(before, after);

    let mut via_unit = Array2::<f64>::eye(2);
    rgmin::bfgs_hessian_update(&mut via_unit, &step, &gradient);
    assert_eq!(
        via_unit
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        after
    );
}

/// `B = I` and `s = y = (1, 0)` passes the curvature check. The formula
/// stores the same bits, so the checked form returns false and the matrix
/// stays bit-identical.
#[test]
fn bfgs_hessian_update_checked_returns_false_when_the_formula_stores_the_same_bits() {
    let mut hessian = Array2::<f64>::eye(2);
    let saved: Vec<u64> = hessian.iter().map(|value| value.to_bits()).collect();
    let s = Array1::from_vec(vec![1.0, 0.0]);
    let y = Array1::from_vec(vec![1.0, 0.0]);
    let curvature = rgmin::vecops::dot(y.view(), s.view());
    assert!(curvature > 1e-12);
    let bs = hessian.dot(&s);
    let sbs = rgmin::vecops::dot(s.view(), bs.view());
    assert!(sbs.abs() > 1e-12);

    assert!(!rgmin::bfgs_hessian_update_checked(&mut hessian, &s, &y));
    assert_eq!(
        hessian
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        saved
    );
}
