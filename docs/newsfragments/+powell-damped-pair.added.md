`LbfgsPairs::push_damped` stores Powell's damped gradient change, and
`LbfgsPairs::push_damped_initial` does so with `B s = s / inverse_hessian`.
`secant::POWELL_CURVATURE_FRACTION` is 0.2. `Lbfgs::minimize` does not
call either method, so a default relaxation is unchanged.
