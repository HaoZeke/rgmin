

Conjugate gradients
-------------------

Two steps share the Polak-Ribière coefficient. ``Method::eon_cg`` is that coefficient with the Powell restart at 0.5, and the session still line-searches. ``minimize_eon_cg`` is the client step: one curvature probe, no line search, then the per-atom cap.

``Solver::set_cg_probe`` gives that probe to an unconstrained session of nonlinear CG. A positive finite length is the distance of one extra gradient along the unit search direction. The step is the one-dimensional Newton length from the two directional derivatives (Sheppard, Terrell, and Henkelman, J. Chem. Phys. 128, 134106 (2008), `https://doi.org/10.1063/1.2841941 <https://doi.org/10.1063/1.2841941>`_). On a curved session both gradients are the tangent gradients. Curvature that is not positive and finite uses a positive finite per-atom cap, then the Euclidean cap, then ``istep`` times the direction length, and the direction norm when that length is not positive and finite. The stored direction is unscaled. A refused trial or an uphill direction restarts from steepest descent. Zero clears the probe. A negative, NaN, or infinite length is rejected and leaves any installed probe in place. Leaving the probe unset keeps the line search.

The listing is ``examples/tutorial_cg.rs``, whole. Continuous integration runs it, so it is the program as it builds.

.. code:: rust

    //! Line-search-free conjugate gradients, the eOn client step.
    //!
    //! `cargo run --example tutorial_cg`

    use rgmin::{EonCg, minimize_eon_cg};

    fn main() {
        let mut x = vec![1.0, -2.0, 0.5];
        let opts = EonCg::default().with_gtol(1e-8).with_max_iter(200);
        let report = minimize_eon_cg(
            &mut x,
            |xs, gs| {
                let mut f = 0.0;
                for (x, g) in xs.iter().zip(gs.iter_mut()) {
                    f += x * x;
                    *g = 2.0 * x;
                }
                f
            },
            &opts,
        );
        assert!(report.converged, "grad {}", report.grad);
        assert!(report.energy < 1e-12, "energy {}", report.energy);
        assert!(x.iter().all(|v| v.abs() < 1e-5), "{x:?}");
    }

``Method::polak_ribiere_plus`` is SciPy's ``method="CG"``: ``max(0, β)``. The Python session named ``cg`` uses that coefficient with a strong Wolfe search, because SciPy does. The eOn client step does not.
