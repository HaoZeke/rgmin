L-BFGS hosts can take the Barzilai-Borwein BB2 inverse-Hessian scale
and drop one curvature span. `lbfgs_bb2_inverse_scale` returns
`(s·y)/(y·y)` when that quotient is finite and positive, and the
caller's fallback otherwise. `lbfgs_exclude_nonpositive_block` zeros
the `s` and `y` span whose index-order dot is finite and not positive.
Both products are `vecops::dot_ordered`. C:
`rgmin_lbfgs_bb2_inverse_scale` and
`rgmin_lbfgs_exclude_nonpositive_block`, with the `xts_lbfgs_*`
aliases and the C++ wrappers. Pass the scale to `lbfgs_direction` as
`LbfgsH0::Scale`. ABI minor 76. No struct changes, so the layout
revision stays 7.
