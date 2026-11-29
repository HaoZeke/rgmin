C: `rgmin_sr1_hessian_update` applies the dense SR1 Hessian update
(Nocedal and Wright, equation 6.24) in place to a row-major `n` by
`n` matrix. With `d = y - B s` it adds the outer product of `d` with
itself divided by `d . s`. It returns `RGMIN_SUCCESS` (0) when a
stored bit changes, and `RGMIN_HESSIAN_UPDATE_SKIPPED` (8) when the
absolute value of `d . s` is at most `1e-12`, or that absolute value
is below `1e-8 |d| |s|`, or the step or the gradient change is not
finite, or `d . s` is not finite, or the correction writes the same
bits (the buffer is unchanged). It returns `RGMIN_INVALID_PARAMETER`
(1) when `n` is not positive or a pointer is null, and
`rgmin_last_error` names that refusal. An `n` whose matrix does not
fit returns `RGMIN_INTERNAL_ERROR`. The lengths are `vecops::nrm2`
and the product is the one `sr1_hessian_update` forms. The entry
calls `sr1_hessian_update`. `xts.h` aliases the entry. ABI minor 75.
No struct changes, so the layout revision stays 7.
