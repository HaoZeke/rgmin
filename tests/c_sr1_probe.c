#include "rgmin.h"
rgmin_status_t (*const sr1)(int64_t, double *, const double *, const double *) = rgmin_sr1_hessian_update;
int main(void) { return sr1 == 0; }
