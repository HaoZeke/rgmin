C: a dense BFGS or SR1 curvature-floor refusal now returns
`RGMIN_HESSIAN_CURVATURE_REFUSED` (9) and leaves the buffer unchanged.
Earlier releases reported that floor refusal as
`RGMIN_HESSIAN_UPDATE_SKIPPED` (8). `rgmin_last_error` names the
product. BFGS compares `vecops::dot` of the gradient change and the
step, then the absolute value of `vecops::dot` of the step and the
Hessian times the step, with `RGMIN_HESSIAN_CURVATURE_FLOOR`. SR1
compares the absolute value of the `d . s` product
`sr1_hessian_update` forms with that floor, then with
`RGMIN_SR1_DENOMINATOR_SKIP` times `vecops::nrm2` of `d` times
`vecops::nrm2` of the step. `RGMIN_HESSIAN_UPDATE_SKIPPED` stays 8 and
means the formula stored the same bits. For SR1 it also means the
step, the gradient change, or the denominator is not finite. The skip
does not set `rgmin_last_error`. Callers that treated code 8 as that
refusal now read the new status. The BFGS and SR1 entries still share
one formula each with the Rust update. ABI minor 77. No struct
changes, so the layout revision stays 7.
