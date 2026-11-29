Session nonlinear CG can take an opt-in secant step.
`Solver::set_cg_probe` with a positive finite length spends one extra
gradient along the unit search direction and steps by the
one-dimensional Newton length (Sheppard, Terrell, and Henkelman,
J. Chem. Phys. 128, 134106 (2008), https://doi.org/10.1063/1.2841941).
The unit direction has length 1 in the manifold metric. On a curved
session the direction and the probe are projected onto the tangent
space, both gradients are the Riemannian gradients, and each slope is
the metric inner product of that gradient with the retraction
velocity. Sphere and Stiefel use the induced Euclidean metric. After
an accepted step the next direction is built from the preconditioned
Riemannian gradient. A positive-curvature step is still clipped by the session
caps. For f = x^2/2 at x = 1 and probe 1e-6 the Newton length is 1,
the default per-atom cap 0.2 leaves x at 0.8, and clearing both caps
leaves x at 0. Curvature that is not positive and finite uses a
positive finite per-atom cap as the coefficient of the unit direction,
then the Euclidean cap, then `istep` times the Euclidean length of the
direction, and the direction norm when that length is not positive and
finite. On a flat kind that coefficient is the Euclidean length of the
whole step, not the largest-atom scaling of the trial clip. The
stored direction is unscaled. A refused trial or an uphill direction
restarts from steepest descent. Zero clears the probe. A
negative, NaN, or infinite length is rejected and leaves any installed
probe in place. Leaving the probe unset keeps the line search.
`rgmin_solver_set_cg_probe`, the C++ `cg_probe`
option, and the Python `cg_probe` keyword set the same length. ABI
minor 74. No struct changes, so the layout revision stays 7.
