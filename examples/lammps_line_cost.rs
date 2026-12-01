//! Rosenbrock-2 cost of the default L-BFGS runs and one opt-in search.
//!
//! The start is the one in `examples/lbfgs_ftol.rs`. The opt-in walk uses
//! the quadratic style, `dmax` of 0.1, a gradient tolerance of 1e-6, and
//! at most 8000 steps.
//!
//! `cargo run --release --example lammps_line_cost`

use std::time::Instant;

use ndarray::{Array1, ArrayView1, array};
use rgmin::nlcg::lammps_line::{self, DMAX, Style};
use rgmin::{Control, Lbfgs, LbfgsStep, LineSearch, Method, Oracle, minimize_method};

fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut value = 0.0;
    let mut gradient = Array1::zeros(x.len());
    for i in 0..x.len() - 1 {
        let a = 1.0 - x[i];
        let b = x[i + 1] - x[i] * x[i];
        value += a * a + 100.0 * b * b;
        gradient[i] += -2.0 * a - 400.0 * x[i] * b;
        gradient[i + 1] += 200.0 * b;
    }
    (value, gradient)
}

fn main() {
    let x0 = array![-1.2, 1.0];

    let started = Instant::now();
    let mut capped = Lbfgs::default();
    let (value, _x, evals) = capped.minimize(x0.view(), 200, |v| Some(rosenbrock(v)));
    println!(
        "default_cap_rosenbrock2 evals {evals} value {value:.16e} seconds {:.6}",
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let mut wolfe = Lbfgs::default();
    wolfe.step = LbfgsStep::Wolfe;
    wolfe.ftol = 0.0;
    let (value, _x, evals) = wolfe.minimize(x0.view(), 100_000, |v| Some(rosenbrock(v)));
    println!(
        "default_wolfe_rosenbrock2 evals {evals} value {value:.16e} seconds {:.6}",
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let obj = Oracle::unbounded(2, rosenbrock);
    let control = Control::default().with_maxiter(200).with_gtol(1e-6);
    let report = minimize_method(
        &obj,
        x0.clone(),
        &control,
        Method::Steepest,
        LineSearch::default(),
    )
    .expect("steepest");
    println!(
        "default_steepest_brent evals {} value {:.16e} steps {} seconds {:.6}",
        report.evals,
        report.value,
        report.steps,
        started.elapsed().as_secs_f64()
    );

    let mut point = x0.to_vec();
    let started = Instant::now();
    let report = lammps_line::steepest(Style::Quadratic, &mut point, DMAX, 1e-6, 8_000, |x| {
        let view = ArrayView1::from(x);
        let (value, gradient) = rosenbrock(view);
        (value, gradient.to_vec())
    });
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "optin_quadratic_rosenbrock2 evals {} value {:.16e} steps {} ginf {:.6e} seconds {:.6}",
        report.evaluations, report.value, report.steps, report.gradient_inf, seconds
    );
}
