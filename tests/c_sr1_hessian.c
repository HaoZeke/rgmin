/* Dense SR1 Hessian update through the public header.
 * Row-major n by n, updated in place. B + d d^T / (d . s), d = y - B s.
 * RGMIN_HESSIAN_UPDATE_SKIPPED leaves the buffer alone. */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rgmin.h"
#include "xts.h"

static int same(const double *got, const double *want, size_t n) {
    return memcmp(got, want, n * sizeof(double)) == 0;
}

int main(void) {
    rgmin_status_t (*alias)(int64_t, double *, const double *, const double *) =
        xts_sr1_hessian_update;
    rgmin_status_t (*const probe)(int64_t, double *, const double *, const double *) =
        rgmin_sr1_hessian_update;
    double h[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double s[3] = {1.0, 0.0, 0.0};
    double y[3] = {2.0, 1.0, 0.5};
    double d[3] = {1.0, 1.0, 0.5};
    double want[9];
    double kept[4] = {0.0, 0.0, 0.0, 7.5};
    double saved[4];
    double axis[2] = {1.0, 0.0};
    double y_floor[2] = {1e-12, 0.0};
    double y_rel[2] = {1e-10, 1.0};
    int i, j;

    (void)alias;
    if (probe == 0 || alias == 0) {
        fprintf(stderr, "sr1 symbol missing\n");
        return 2;
    }
    if (RGMIN_ABI_VERSION_MINOR < 75) {
        fprintf(stderr, "ABI minor %d\n", RGMIN_ABI_VERSION_MINOR);
        return 2;
    }

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            want[i * 3 + j] = (i == j ? 1.0 : 0.0) + d[i] * d[j] / 1.0;
        }
    }
    if (want[0] != 2.0 || want[1] != 1.0 || want[2] != 0.5 || want[4] != 2.0 || want[5] != 0.5 ||
        want[8] != 1.25) {
        fprintf(stderr, "hand product drifted\n");
        return 3;
    }
    if (rgmin_sr1_hessian_update(3, h, s, y) != RGMIN_SUCCESS || !same(h, want, 9)) {
        fprintf(stderr, "rank-one rc message [%s]\n", rgmin_last_error());
        return 4;
    }

    memcpy(saved, kept, sizeof saved);
    if (rgmin_sr1_hessian_update(2, kept, axis, y_floor) != RGMIN_HESSIAN_UPDATE_SKIPPED ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "absolute floor rc message [%s]\n", rgmin_last_error());
        return 5;
    }
    if (rgmin_sr1_hessian_update(2, kept, axis, y_rel) != RGMIN_HESSIAN_UPDATE_SKIPPED ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "relative floor rc message [%s]\n", rgmin_last_error());
        return 6;
    }

    if (rgmin_sr1_hessian_update(-3, kept, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n < 1 rc message [%s]\n", rgmin_last_error());
        return 7;
    }
    if (rgmin_sr1_hessian_update(0, kept, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n == 0 rc message [%s]\n", rgmin_last_error());
        return 8;
    }
    if (rgmin_sr1_hessian_update(2, NULL, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null hessian rc message [%s]\n", rgmin_last_error());
        return 9;
    }
    if (rgmin_sr1_hessian_update(2, kept, NULL, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null step rc message [%s]\n", rgmin_last_error());
        return 10;
    }
    if (rgmin_sr1_hessian_update(2, kept, axis, NULL) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null gradient rc message [%s]\n", rgmin_last_error());
        return 11;
    }

    int64_t n_square = (int64_t)1 << (sizeof(size_t) * 4);
    if (rgmin_sr1_hessian_update(n_square, kept, axis, y_rel) != RGMIN_INTERNAL_ERROR ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n*n overflows") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n*n overflow rc message [%s]\n", rgmin_last_error());
        return 12;
    }
    {
        int64_t n30 = (int64_t)1 << 30;
        const char *fit = sizeof(size_t) < 8 ? "rgmin_sr1_hessian_update: n*n overflows"
                                              : "rgmin_sr1_hessian_update: matrix does not fit";
        if (rgmin_sr1_hessian_update(n30, kept, axis, y_rel) != RGMIN_INTERNAL_ERROR ||
            strcmp(rgmin_last_error(), fit) != 0 || !same(kept, saved, 4)) {
            fprintf(stderr, "matrix fit rc message [%s]\n", rgmin_last_error());
            return 13;
        }
    }
    return 0;
}
