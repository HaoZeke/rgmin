Session nonlinear CG can take an opt-in secant step.
`Solver::set_cg_probe` with a positive finite length spends one extra
gradient along the unit search direction and steps by the
one-dimensional Newton length (Sheppard, Terrell, and Henkelman,
J. Chem. Phys. 128, 134106 (2008), https://doi.org/10.1063/1.2841941).
On a curved session both gradients are the tangent gradients.
Curvature that is not positive and finite uses a positive finite
per-atom cap, then the Euclidean cap, then `istep` times the direction
length, and the direction norm when that length is not positive and
finite. The stored direction is unscaled. A refused trial or an uphill
direction restarts from steepest descent. Zero clears the probe. A
negative, NaN, or infinite length is rejected and leaves any installed
probe in place. Leaving the probe unset keeps the line search.
`rgmin_solver_set_cg_probe`, the C++ `cg_probe`
option, and the Python `cg_probe` keyword set the same length. ABI
minor 74. No struct changes, so the layout revision stays 7.
