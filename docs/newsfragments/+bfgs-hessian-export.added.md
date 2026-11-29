C: `rgmin_bfgs_hessian_update` applies the dense BFGS Hessian update
(Nocedal and Wright, equation 6.19) in place to a row-major `n` by
`n` matrix. A symmetric finite input gives a bit-symmetric output. It returns
`RGMIN_SUCCESS` (0) when a stored bit changes,
`RGMIN_HESSIAN_UPDATE_SKIPPED` (8, the `rgmin_status_t` value after
`RGMIN_NOT_CONVERGED`) when the product of the gradient change and the
step is at most `1e-12` (a negative product included), or the absolute
value of `s` transpose `H` `s` is at most `1e-12`, or the formula
writes the same bits (the buffer is unchanged). A negative `s`
transpose `H` `s` whose absolute value is above `1e-12` is applied.
It returns `RGMIN_INVALID_PARAMETER` (1) when `n` is not positive or a
pointer is null, and `rgmin_last_error` names that refusal. The
curvature product is `vecops::dot`. The entry calls
`bfgs_hessian_update`. `xts.h` aliases the entry and the skip status.
ABI minor 73. No struct changes, so the layout revision stays 7.
