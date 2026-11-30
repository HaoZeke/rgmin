The Rust `bfgs_hessian_update` again returns nothing, as in 0.9.0.
It still leaves the matrix unchanged when the curvature check refuses
the pair. `bfgs_hessian_update_checked` returns whether any stored
bit changed, so a refused pair or a formula that writes the same
bits returns false.
