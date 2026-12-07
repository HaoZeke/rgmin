Laplace, PSIS, and Bridge Quadrature
------------------------------------

``rgmin::laplace_quad`` evaluates normalizing integrals
:math:`Z = \int_\Omega \exp(\ell(x))\,dx` in arbitrary dimension
:math:`d \ge 1` around the mode :math:`x_{\mathrm{MAP}}` and observed
information :math:`H_{\mathrm{MAP}} = -\nabla^2 \ell(x_{\mathrm{MAP}})`.
It combines three self-diagnosing tiers:

1. **Tier 1 (Deterministic Laplace quadrature)**: 1D Split-Laplace core
   (:math:`\pm c\sigma` with :math:`c = \sqrt{-2\ln\mathrm{tol}}` adaptive
   Gauss–Legendre plus arctan far tails) or
   multidimensional Rue (2009) INLA Central Composite Design (CCD) quadrature.
2. **Tier 2 (PSIS-Laplace)**: multivariate Student-:math:`t_\nu` importance
   sampling with Zhang & Stephens (2009) / Vehtari et al. (2024) Generalized
   Pareto upper-tail shape :math:`\hat{k}` and Kish effective sample size.
3. **Tier 3 (Slice MCMC + Bridge Sampling)**: Neal (2003) Algorithm 4
   random-direction doubling slice MCMC paired with Meng & Wong (1996)
   optimal bridge sampling centered on the empirical posterior covariance.

The full runnable program lives in ``examples/tutorial_laplace_quad.rs`` and
benchmarks 1D skewed Gamma, 1D boundary-truncated half-Gaussian, 2D curved
Rosenbrock banana, and 3D correlated Gaussian targets.

.. code:: bash

    cargo run --release --example tutorial_laplace_quad

.. code:: rust

    use core::f64::consts::PI;
    use rgmin::laplace_quad::{LaplaceQuadOptions, integrate_laplace_1d, integrate_laplace_nd};

    let opts = LaplaceQuadOptions::default();

    // 1D skewed Gamma(4, 1): exact ln Z = ln Γ(4) = ln 6
    let gamma = integrate_laplace_1d(
        |x| if x > 0.0 { 3.0 * x.ln() - x } else { f64::NEG_INFINITY },
        0.0,
        40.0,
        3.0,
        &opts,
    )?;

    // 2D curved Rosenbrock banana: exact ln Z = ln(2π σ_y)
    let banana = integrate_laplace_nd(
        |x| {
            let r = (x[1] - 0.4 * (x[0] * x[0] - 1.0)) / 0.5;
            -0.5 * x[0] * x[0] - 0.5 * r * r
        },
        &[-12.0, -12.0],
        &[12.0, 12.0],
        &[0.1, -0.3],
        &LaplaceQuadOptions::default().with_sample_counts(512, 512, 2048),
    )?;

When the caller already holds ``(x_MAP, H_MAP)`` from
:doc:`newton` or :doc:`scg`, pass them directly to
``integrate_laplace_nd_at_mode`` to skip mode discovery.
See :doc:`../explanation/laplace-quad` for the tier selection mathematics and
diagnostic criteria.
