//! Secant line step for session nonlinear CG.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use ndarray::{Array1, ArrayView1, array};
use rgmin::{Accept, Conjugacy, ConjugacyContext, Control, Method, Oracle, Solver};

const DIAG: [f64; 4] = [1.0, 2.0, 3.0, 4.0];

fn quadratic(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let g = Array1::from_iter(x.iter().zip(DIAG).map(|(v, d)| d * v));
    (0.5 * x.dot(&g), g)
}

fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let n = x.len();
    let mut value = 0.0;
    let mut grad = Array1::zeros(n);
    for i in 0..n - 1 {
        let gap = 1.0 - x[i];
        let curve = x[i + 1] - x[i] * x[i];
        value += gap * gap + 100.0 * curve * curve;
        grad[i] += -2.0 * gap - 400.0 * x[i] * curve;
        grad[i + 1] += 200.0 * curve;
    }
    (value, grad)
}

fn control() -> Control {
    Control::default()
        .with_maxiter(50)
        .with_gtol(1e-9)
        .with_istep(0.2)
}

fn counted(calls: &Arc<AtomicUsize>) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) {
    let seen = Arc::clone(calls);
    move |x| {
        seen.fetch_add(1, Ordering::Relaxed);
        quadratic(x)
    }
}

fn clear_caps(solver: &mut Solver) {
    solver.set_atom_maxmove(0.0);
    solver.set_maxmove(-1.0);
}

fn cosine(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.dot(b) / (a.dot(a) * b.dot(b)).sqrt()
}

fn diag_grad(x: ArrayView1<f64>, diag: &[f64]) -> Array1<f64> {
    Array1::from_iter(x.iter().zip(diag).map(|(v, d)| d * v))
}

/// Exact step along `-g` for `f = 0.5 x diag x`.
fn newton_along_steepest(x: &Array1<f64>, diag: &[f64]) -> Array1<f64> {
    let g = diag_grad(x.view(), diag);
    let ag = Array1::from_iter(g.iter().zip(diag).map(|(v, d)| d * v));
    x - &(g.dot(&g) / g.dot(&ag) * &g)
}

#[test]
fn the_secant_step_is_linear_cg_on_a_quadratic() {
    let calls = Arc::new(AtomicUsize::new(0));
    let obj = Oracle::unbounded(4, counted(&calls));
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    let mut steps = 0;
    loop {
        steps += 1;
        if solver.step(&obj, &mut x).unwrap().grad_norm < 1e-9 {
            break;
        }
        assert!(steps < 5, "no finite termination: x={x}");
    }
    assert!(steps <= 4, "four distinct eigenvalues took {steps} steps");
    assert!(x.iter().all(|v| v.abs() < 1e-9), "x={x}");
    assert_eq!(calls.load(Ordering::Relaxed), 2 * steps + 1);
}

#[test]
fn a_zero_probe_length_keeps_the_line_search() {
    let mut runs = Vec::new();
    for clear in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let obj = Oracle::unbounded(4, counted(&calls));
        let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
        if clear {
            assert!(solver.set_cg_probe(0.01));
            assert!(solver.set_cg_probe(0.0));
        }
        let mut x = array![1.0, -1.0, 0.5, 2.0];
        for _ in 0..3 {
            solver.step(&obj, &mut x).unwrap();
        }
        runs.push((x, calls.load(Ordering::Relaxed)));
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn a_negative_or_non_finite_probe_length_is_rejected() {
    for length in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut runs = Vec::new();
        for reject in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let obj = Oracle::unbounded(4, counted(&calls));
            let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
            assert!(solver.set_cg_probe(0.01));
            if reject {
                assert!(!solver.set_cg_probe(length), "{length}");
            }
            let mut x = array![1.0, -1.0, 0.5, 2.0];
            for _ in 0..3 {
                solver.step(&obj, &mut x).unwrap();
            }
            runs.push((x, calls.load(Ordering::Relaxed)));
        }
        assert_eq!(runs[0], runs[1], "length {length} cleared the probe");
    }
}

fn well(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let r2 = x.dot(&x);
    (-0.5 * r2 + 0.25 * r2 * r2, x.mapv(|v| v * (r2 - 1.0)))
}

fn one_well_step(probe: bool) -> (Array1<f64>, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let obj = Oracle::unbounded(3, move |x: ArrayView1<f64>| {
        seen.fetch_add(1, Ordering::Relaxed);
        well(x)
    });
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 3);
    solver.set_atom_maxmove(0.2);
    if probe {
        assert!(solver.set_cg_probe(0.01));
    }
    let mut x = array![0.1, 0.0, 0.0];
    solver.step(&obj, &mut x).unwrap();
    (x, calls.load(Ordering::Relaxed))
}

#[test]
fn negative_curvature_takes_the_atom_cap() {
    let (probed, probed_calls) = one_well_step(true);
    let (_plain, plain_calls) = one_well_step(false);
    assert!((probed[0] - 0.3).abs() < 1e-12, "x={probed}");
    assert_eq!((probed[1], probed[2]), (0.0, 0.0));
    assert_ne!(
        probed_calls, plain_calls,
        "the atom-cap point is also where the line search stops"
    );
}

#[test]
fn an_uphill_direction_restarts_from_steepest_descent() {
    let obj = Oracle::unbounded(4, quadratic);
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    solver.step(&obj, &mut x).unwrap();
    // g(-x) = -g(x) on this diagonal quadratic, so the retained
    // direction points uphill at the reflected point.
    x.mapv_inplace(|v| -v);
    let start = x.clone();
    let (_, g) = quadratic(start.view());
    let ag = Array1::from_iter(g.iter().zip(DIAG).map(|(v, d)| d * v));
    let expected = &start - &(g.dot(&g) / g.dot(&ag) * &g);
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(f64::abs).sum();
    assert!(err < 1e-10, "x={x} expected={expected}");
}

#[test]
fn the_probe_direction_does_not_depend_on_istep() {
    let mut runs = Vec::new();
    for istep in [0.2, 1.0] {
        let obj = Oracle::unbounded(4, quadratic);
        let control = control().with_istep(istep);
        let mut solver = Solver::new(Method::from_name("hager_zhang").unwrap(), control, 4);
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(0.01));
        let mut x = array![1.0, -1.0, 0.5, 2.0];
        for _ in 0..3 {
            solver.step(&obj, &mut x).unwrap();
        }
        runs.push(x);
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn a_refused_trial_restarts_from_steepest_descent() {
    let session = || {
        let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(0.01));
        solver.set_accept(Accept::Energy);
        solver
    };
    let mut x1 = array![1.0, -1.0, 0.5, 2.0];
    session()
        .step(&Oracle::unbounded(4, quadratic), &mut x1)
        .unwrap();
    // A deep value at the first iterate makes every later trial a rise.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let pit = x1.clone();
    let obj = Oracle::unbounded(4, move |x: ArrayView1<f64>| {
        log.lock().unwrap().push(x.to_owned());
        let (f, g) = quadratic(x);
        (if x == pit { f - 10.0 } else { f }, g)
    });
    let mut solver = session();
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    solver.step(&obj, &mut x).unwrap();
    assert_eq!(x, x1);
    solver.step(&obj, &mut x).unwrap();
    assert_eq!(x, x1, "the second step is refused");
    let before = seen.lock().unwrap().len();
    solver.step(&obj, &mut x).unwrap();
    let probe = &seen.lock().unwrap()[before] - &x1;
    let (_, g) = quadratic(x1.view());
    let cos = -probe.dot(&g) / (probe.dot(&probe) * g.dot(&g)).sqrt();
    assert!(
        (cos - 1.0).abs() < 1e-12,
        "probe {probe} is not along -g {g}"
    );
}

fn rosenbrock_run(probe: bool) -> (Array1<f64>, usize, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let obj = Oracle::unbounded(2, move |x: ArrayView1<f64>| {
        seen.fetch_add(1, Ordering::Relaxed);
        rosenbrock(x)
    });
    let control = Control::default()
        .with_maxiter(10_000)
        .with_gtol(1e-6)
        .with_istep(0.2);
    let mut solver = Solver::new(Method::from_name("hager_zhang").unwrap(), control, 2);
    clear_caps(&mut solver);
    if probe {
        assert!(solver.set_cg_probe(0.01));
    }
    solver.set_accept(Accept::Energy);
    let mut x = array![-1.2, 1.0];
    for step in 1..=500 {
        let report = solver.step(&obj, &mut x).unwrap();
        if report.grad_norm < 1e-6 {
            return (x, step, calls.load(Ordering::Relaxed));
        }
    }
    panic!("stalled at x={x}");
}

#[test]
fn hager_zhang_with_the_probe_does_not_freeze_on_rosenbrock() {
    let (x, steps, calls) = rosenbrock_run(true);
    let (_plain, plain_steps, plain_calls) = rosenbrock_run(false);
    assert!(
        (&x - &array![1.0, 1.0]).mapv(f64::abs).sum() < 1e-5,
        "x={x}"
    );
    assert!(
        steps != plain_steps || calls != plain_calls,
        "unset probe matches the probed run: steps {steps} calls {calls}"
    );
}

#[test]
fn an_accepted_steepest_fallback_restarts_at_the_new_gradient() {
    const DIAG2: [f64; 2] = [1.0, 4.0];
    let quad = |x: ArrayView1<f64>| {
        let g = diag_grad(x, &DIAG2);
        (0.5 * x.dot(&g), g)
    };
    let start = array![1.0, -0.7];
    let g0 = diag_grad(start.view(), &DIAG2);
    let d0 = -&g0;
    let mut solver = Solver::new(Method::from_name("hager_zhang").unwrap(), control(), 2);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    solver.set_accept(Accept::Energy);
    let mut x = start.clone();
    solver.step(&Oracle::unbounded(2, quad), &mut x).unwrap();
    let g1 = diag_grad(x.view(), &DIAG2);
    let beta1 = Conjugacy::HagerZhang.beta(&ConjugacyContext {
        current_gradient: g1.view(),
        previous_gradient: g0.view(),
        previous_direction: d0.view(),
    });
    let d1 = &(-&g1) + &(beta1 * &d0);
    assert!(
        g1.dot(&d1) < 0.0,
        "the conjugate direction was replaced before the fallback"
    );
    let g_new = array![0.0, 1.0];
    let beta_bug = Conjugacy::HagerZhang.beta(&ConjugacyContext {
        current_gradient: g_new.view(),
        previous_gradient: g1.view(),
        previous_direction: d1.view(),
    });
    let steep = -&g_new;
    let buggy = &steep + &(beta_bug * &d1);
    let bug_cos = cosine(&buggy, &steep);
    assert!(
        bug_cos < 0.999,
        "refused-direction update coincides with steepest: {bug_cos}"
    );
    let anchor = x.clone();
    let (f_anchor, _) = quad(anchor.view());
    let fallback = &anchor - &(0.1 * &g1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let mark = fallback.clone();
    let g_keep = g1.clone();
    let obj = Oracle::unbounded(2, move |point: ArrayView1<f64>| {
        log.lock().unwrap().push(point.to_owned());
        let miss: f64 = point
            .iter()
            .zip(mark.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        if miss < 1e-8 {
            (f_anchor - 1.0, g_new.clone())
        } else {
            (f_anchor + 1.0, g_keep.clone())
        }
    });
    solver.step(&obj, &mut x).unwrap();
    let landed = (&x - &fallback).mapv(f64::abs).sum();
    assert!(landed < 1e-8, "x={x} fallback={fallback}");
    seen.lock().unwrap().clear();
    let at = x.clone();
    solver.step(&obj, &mut x).unwrap();
    let calls = seen.lock().unwrap();
    assert!(!calls.is_empty(), "the next step did not probe");
    let probe = &calls[0] - &at;
    let plen = probe.dot(&probe).sqrt();
    assert!((plen - 0.01).abs() < 1e-8, "length {plen} is not the probe");
    let cos = cosine(&probe, &steep);
    assert!(
        (cos - 1.0).abs() < 1e-8,
        "probe {probe} cosine {cos} with -g; refused update cosine {bug_cos}"
    );
}

#[test]
fn an_uphill_replacement_restarts_from_the_gradient_at_the_new_point() {
    let start = array![1.0, -1.0, 0.5, 2.0];
    let g0 = diag_grad(start.view(), &DIAG);
    let d0 = -&g0;
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = start.clone();
    solver
        .step(&Oracle::unbounded(4, quadratic), &mut x)
        .unwrap();
    let g1 = diag_grad(x.view(), &DIAG);
    let beta1 = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g1.view(),
        previous_gradient: g0.view(),
        previous_direction: d0.view(),
    });
    let d1 = &(-&g1) + &(beta1 * &d0);
    // The retained direction is parallel to the gradient here, so it is
    // uphill, and that gradient is not the one stored from the previous
    // point. Reflecting x makes those two steepest directions the same
    // vector, which cannot tell a restarted step from the old coefficient.
    let moved = Array1::from_iter(d1.iter().zip(DIAG).map(|(v, a)| v / a));
    let g_moved = diag_grad(moved.view(), &DIAG);
    assert!(
        g_moved.dot(&d1) > 0.0,
        "direction is downhill at the new point"
    );
    x.assign(&moved);
    let expected = newton_along_steepest(&x, &DIAG);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let obj = Oracle::unbounded(4, move |point: ArrayView1<f64>| {
        log.lock().unwrap().push(point.to_owned());
        quadratic(point)
    });
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(f64::abs).sum();
    assert!(err < 1e-8, "x={x} expected={expected}");
    let g_arrival = diag_grad(x.view(), &DIAG);
    let steep = -&g_arrival;
    // The coefficient the refused direction would have produced, and the
    // one from the gradient at the restart point. Neither is steepest.
    let beta_premove = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g_arrival.view(),
        previous_gradient: g1.view(),
        previous_direction: d1.view(),
    });
    let d_restart = -&g_moved;
    let beta_local = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g_arrival.view(),
        previous_gradient: g_moved.view(),
        previous_direction: d_restart.view(),
    });
    let from_premove = &steep + &(beta_premove * &d1);
    let from_local = &steep + &(beta_local * &d_restart);
    assert!(
        cosine(&from_premove, &steep) < 0.999,
        "pre-move coefficient coincides with steepest"
    );
    assert!(
        cosine(&from_local, &steep) < 0.999,
        "coefficient at the restart point coincides with steepest"
    );
    seen.lock().unwrap().clear();
    let at = x.clone();
    solver.step(&obj, &mut x).unwrap();
    let calls = seen.lock().unwrap();
    assert!(!calls.is_empty(), "the next step did not probe");
    let probe = &calls[0] - &at;
    let plen = probe.dot(&probe).sqrt();
    assert!((plen - 0.01).abs() < 1e-8, "length {plen} is not the probe");
    let cos = cosine(&probe, &steep);
    assert!(
        (cos - 1.0).abs() < 1e-8,
        "probe {probe} cosine {cos} with -g"
    );
}

#[test]
fn the_sphere_probe_takes_the_finite_difference_newton_length() {
    use rgmin::{Manifold, ManifoldKind};
    let kind = ManifoldKind::Sphere;
    let start = array![0.6, -0.8];
    let rgrad = kind.egrad2rgrad(&start, &array![0.0, 1.0]);
    let norm = rgrad.dot(&rgrad).sqrt();
    let unit = -&rgrad / norm;
    let phi = |t: f64| kind.retract(&start, &(&unit * t))[1];
    let h = 1e-4;
    let slope = (phi(h) - phi(0.0)) / h;
    let curve = (phi(h) - 2.0 * phi(0.0) + phi(-h)) / (h * h);
    let newton = -slope / curve;
    let expected = kind.retract(&start, &(&unit * newton));
    // istep is 1 and both caps are clear, so a discarded curvature
    // steps by the direction norm.
    let fallback = kind.retract(&start, &(&unit * norm));
    let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x[1], array![0.0, 1.0]));
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 2);
    solver.set_manifold(kind.clone());
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = start;
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(|v| v * v).sum().sqrt();
    let fell = (&x - &fallback).mapv(|v| v * v).sum().sqrt();
    assert!(
        err < 5e-3,
        "x={x} finite-difference point={expected} err={err}"
    );
    assert!(fell > 5e-2, "took the direction-norm fallback x={x}");
    assert!(
        (x.dot(&x).sqrt() - 1.0).abs() < 1e-12,
        "left the sphere {x}"
    );
}

#[test]
fn other_methods_ignore_the_probe() {
    let obj = Oracle::unbounded(4, quadratic);
    let mut plain = Solver::new(Method::Steepest, control(), 4);
    let mut probed = Solver::new(Method::Steepest, control(), 4);
    assert!(probed.set_cg_probe(0.01));
    let mut a = array![1.0, -1.0, 0.5, 2.0];
    let mut b = a.clone();
    plain.step(&obj, &mut a).unwrap();
    probed.step(&obj, &mut b).unwrap();
    assert_eq!(a, b);
}
