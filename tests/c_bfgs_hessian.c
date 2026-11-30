/* Dense BFGS Hessian update through the public header.
 * Row-major n by n, updated in place.
 * RGMIN_HESSIAN_CURVATURE_REFUSED leaves the buffer alone when
 * y.s or |s^T H s| is at most RGMIN_HESSIAN_CURVATURE_FLOOR.
 * RGMIN_HESSIAN_UPDATE_SKIPPED leaves the buffer alone when the
 * formula writes the same bits. */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rgmin.h"
#include "xts.h"

static int skip_differs_from_every_status(void) {
    int skip = RGMIN_HESSIAN_UPDATE_SKIPPED;
    int others[] = {
        RGMIN_SUCCESS,           RGMIN_INVALID_PARAMETER, RGMIN_INTERNAL_ERROR,
        RGMIN_UNSUPPORTED_DEVICE, RGMIN_UNAVAILABLE,      RGMIN_CONSTRAINT_ERROR,
        RGMIN_UNMET_STOP,        RGMIN_NOT_CONVERGED, RGMIN_HESSIAN_CURVATURE_REFUSED,
    };
    size_t n = sizeof others / sizeof others[0];
    size_t i;
    fprintf(stderr, "RGMIN_SUCCESS=%d\n", RGMIN_SUCCESS);
    fprintf(stderr, "RGMIN_INVALID_PARAMETER=%d\n", RGMIN_INVALID_PARAMETER);
    fprintf(stderr, "RGMIN_INTERNAL_ERROR=%d\n", RGMIN_INTERNAL_ERROR);
    fprintf(stderr, "RGMIN_UNSUPPORTED_DEVICE=%d\n", RGMIN_UNSUPPORTED_DEVICE);
    fprintf(stderr, "RGMIN_UNAVAILABLE=%d\n", RGMIN_UNAVAILABLE);
    fprintf(stderr, "RGMIN_CONSTRAINT_ERROR=%d\n", RGMIN_CONSTRAINT_ERROR);
    fprintf(stderr, "RGMIN_UNMET_STOP=%d\n", RGMIN_UNMET_STOP);
    fprintf(stderr, "RGMIN_NOT_CONVERGED=%d\n", RGMIN_NOT_CONVERGED);
    fprintf(stderr, "RGMIN_HESSIAN_UPDATE_SKIPPED=%d\n", skip);
    fprintf(stderr, "RGMIN_HESSIAN_CURVATURE_REFUSED=%d\n", RGMIN_HESSIAN_CURVATURE_REFUSED);
    fprintf(stderr, "XTS_HESSIAN_UPDATE_SKIPPED=%d\n", XTS_HESSIAN_UPDATE_SKIPPED);
    fprintf(stderr, "XTS_HESSIAN_CURVATURE_REFUSED=%d\n", XTS_HESSIAN_CURVATURE_REFUSED);
    if (RGMIN_HESSIAN_CURVATURE_REFUSED != XTS_HESSIAN_CURVATURE_REFUSED ||
        RGMIN_HESSIAN_CURVATURE_REFUSED == skip) {
        fprintf(stderr, "floor status alias differs\n");
        return 0;
    }
    if (skip != XTS_HESSIAN_UPDATE_SKIPPED) {
        fprintf(stderr, "xts alias differs\n");
        return 0;
    }
    for (i = 0; i < n; i++) {
        if (skip == others[i]) {
            fprintf(stderr, "skip collides with %d\n", others[i]);
            return 0;
        }
    }
    return 1;
}

static int same(const double *got, const double *want, size_t n) {
    return memcmp(got, want, n * sizeof(double)) == 0;
}

static int symmetric(const double *h, int64_t n) {
    int64_t i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (h[i * n + j] != h[j * n + i]) {
                return 0;
            }
        }
    }
    return 1;
}

static int secant(const double *h, const double *s, const double *y, int64_t n) {
    int64_t i, j;
    for (i = 0; i < n; i++) {
        double acc = 0.0;
        for (j = 0; j < n; j++) {
            acc += h[i * n + j] * s[j];
        }
        if (!(fabs(acc - y[i]) <= 1e-9)) {
            fprintf(stderr, "secant row %lld got %g want %g\n", (long long)i, acc, y[i]);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    rgmin_status_t (*alias)(int64_t, double *, const double *, const double *) =
        xts_bfgs_hessian_update;
    (void)alias;
    double h[4] = {2.0, 0.5, 0.5, 3.0};
    double s[2] = {1.0, 0.25};
    double y[2] = {1.2, 0.4};
    double id[4] = {1.0, 0.0, 0.0, 1.0};
    double zero[4] = {0.0, 0.0, 0.0, 0.0};
    double neg[4] = {-4.0, 0.0, 0.0, -1.0};
    double axis[2] = {1.0, 0.0};
    double y_neg[2] = {-1.0, 0.2};
    double y_one[2] = {1.0, 0.0};
    double y_half[2] = {0.5, 0.0};
    double kept[4] = {1.0, 2.0, 3.0, 4.0};
    double saved[4];
    double h1[1] = {3.0};
    double s1[1] = {2.0};
    double y1[1] = {4.0};

    if (RGMIN_ABI_VERSION_MINOR < 77) {
        fprintf(stderr, "ABI minor %d\n", RGMIN_ABI_VERSION_MINOR);
        return 2;
    }
    if (rgmin_bfgs_hessian_update(2, h, s, y) != RGMIN_SUCCESS || !secant(h, s, y, 2) ||
        !symmetric(h, 2)) {
        return 3;
    }

    memcpy(saved, id, sizeof saved);
    if (rgmin_bfgs_hessian_update(2, id, axis, y_neg) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: y.s <= curvature floor") != 0 ||
        !same(id, saved, 4)) {
        fprintf(stderr, "negative product rc message [%s]\n", rgmin_last_error());
        return 4;
    }

    memcpy(saved, zero, sizeof saved);
    if (rgmin_bfgs_hessian_update(2, zero, axis, y_one) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: |s^T B s| <= curvature floor") !=
            0 ||
        !same(zero, saved, 4)) {
        fprintf(stderr, "step hessian step rc message [%s]\n", rgmin_last_error());
        return 5;
    }

    if (rgmin_bfgs_hessian_update(2, neg, axis, y_half) != RGMIN_SUCCESS ||
        !secant(neg, axis, y_half, 2) || !symmetric(neg, 2)) {
        return 6;
    }

    memcpy(saved, kept, sizeof saved);
    if (rgmin_bfgs_hessian_update(-3, kept, axis, y_one) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n < 1 rc message [%s]\n", rgmin_last_error());
        return 7;
    }
    if (rgmin_bfgs_hessian_update(0, kept, axis, y_one) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n == 0 rc message [%s]\n", rgmin_last_error());
        return 14;
    }
    if (rgmin_bfgs_hessian_update(2, NULL, axis, y_one) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null hessian rc message [%s]\n", rgmin_last_error());
        return 15;
    }
    if (rgmin_bfgs_hessian_update(2, kept, NULL, y_one) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null step rc message [%s]\n", rgmin_last_error());
        return 16;
    }
    if (rgmin_bfgs_hessian_update(2, kept, axis, NULL) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null gradient rc message [%s]\n", rgmin_last_error());
        return 17;
    }
    /* n fits in size_t and n*n does not: 2^(width/2). */
    int64_t n_square = (int64_t)1 << (sizeof(size_t) * 4);
    if (rgmin_bfgs_hessian_update(n_square, kept, axis, y_one) != RGMIN_INTERNAL_ERROR ||
        strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: n*n overflows") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n*n overflow rc message [%s]\n", rgmin_last_error());
        return 18;
    }
    /* n = 2^30. A 64-bit size_t holds the square and not the byte length.
     * A 32-bit size_t refuses the square. */
    {
        int64_t n30 = (int64_t)1 << 30;
        const char *want = sizeof(size_t) < 8
                               ? "rgmin_bfgs_hessian_update: n*n overflows"
                               : "rgmin_bfgs_hessian_update: matrix does not fit";
        if (rgmin_bfgs_hessian_update(-1, kept, axis, y_one) != RGMIN_INVALID_PARAMETER ||
            rgmin_bfgs_hessian_update(n30, kept, axis, y_one) != RGMIN_INTERNAL_ERROR ||
            strcmp(rgmin_last_error(), want) != 0 || !same(kept, saved, 4)) {
            fprintf(stderr, "matrix fit rc message [%s]\n", rgmin_last_error());
            return 19;
        }
    }

    if (rgmin_bfgs_hessian_update(1, h1, s1, y1) != RGMIN_SUCCESS || h1[0] != 2.0 ||
        !secant(h1, s1, y1, 1)) {
        return 8;
    }

    /* Length-16 identity. The gradient change straddles the curvature
     * floor across the two dots, and the matrix must stay put. A pair
     * that reproduces the same bits returns the same-bits skip (8). */
    {
        double eye[256];
        double want[256];
        double step16[16] = {
            0.7842453976366643,   -0.2847391096666039, 0.723440188558639,   1.4209366160636785,
            0.5281885269869475,   -0.7294638892993919, 1.891885224524442,   -0.31537278255153334,
            1.5120080534884122,   1.5790300246761104,  1.1150307907479164,  2.8873003954508447,
            -0.24413798066991932, -0.6214396326378018, 1.5165199594978662, -0.19416646100850699};
        double y16[16] = {
            5.322364465536008e-13,  2.2373324730105696e-13, 4.5099029741633064e-13,
            7.127146399903273e-15,  2.1747641818758426e-13, 4.5382528388339244e-13,
            -7.150692318401632e-14, -7.74437238583621e-14,  1.316100566155207e-15,
            -9.479105696565224e-14, 2.7736913071480163e-13, 1.2954387775686673e-13,
            -6.018893232236052e-14, 3.2302267868327684e-13, 2.1496578803195353e-13,
            1.9892574932509747e-13};
        int32_t straddle_rc;
        int32_t pair_rc;
        int i;
        memset(eye, 0, sizeof eye);
        for (i = 0; i < 16; i++) {
            eye[i * 16 + i] = 1.0;
        }
        memcpy(want, eye, sizeof eye);
        straddle_rc = rgmin_bfgs_hessian_update(16, eye, step16, y16);
        fprintf(stderr, "straddle rc=%d unchanged=%d\n", straddle_rc, same(eye, want, 256));
        if (straddle_rc == RGMIN_SUCCESS || !same(eye, want, 256)) {
            return 10;
        }
        pair_rc = rgmin_bfgs_hessian_update(16, eye, step16, step16);
        fprintf(stderr, "identity-pair rc=%d unchanged=%d\n", pair_rc, same(eye, want, 256));
        if (pair_rc == RGMIN_SUCCESS || !same(eye, want, 256)) {
            return 11;
        }
        if (straddle_rc != RGMIN_HESSIAN_CURVATURE_REFUSED ||
            strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: y.s <= curvature floor") != 0 ||
            pair_rc != RGMIN_HESSIAN_UPDATE_SKIPPED) {
            fprintf(stderr, "straddle message [%s]\n", rgmin_last_error());
            return 12;
        }
        if (!skip_differs_from_every_status()) {
            return 13;
        }
    }

    /* s = 1, y = 1e-13, B = 1e-13 is the floor. s = 1, y = 2, B = 2
     * stores the same bits. s = 1, y = 4, B = 1 stores 4. */
    {
        double floor_h = 1e-13;
        double one = 1.0;
        double tiny = 1e-13;
        if (rgmin_bfgs_hessian_update(1, &floor_h, &one, &tiny) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
            strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: y.s <= curvature floor") != 0 ||
            floor_h != 1e-13) {
            fprintf(stderr, "witness floor [%s] h=%g\n", rgmin_last_error(), floor_h);
            return 20;
        }
        double stale_h = 2.0;
        if (rgmin_bfgs_hessian_update(-1, &stale_h, &one, &tiny) != RGMIN_INVALID_PARAMETER) {
            return 21;
        }
        char stale[128];
        snprintf(stale, sizeof stale, "%s", rgmin_last_error());
        double same_h = 2.0;
        double two = 2.0;
        if (rgmin_bfgs_hessian_update(1, &same_h, &one, &two) != RGMIN_HESSIAN_UPDATE_SKIPPED ||
            same_h != 2.0 || strcmp(rgmin_last_error(), stale) != 0) {
            fprintf(stderr, "witness same-bits [%s] h=%g\n", rgmin_last_error(), same_h);
            return 22;
        }
        double wrote = 1.0;
        double four = 4.0;
        if (rgmin_bfgs_hessian_update(1, &wrote, &one, &four) != RGMIN_SUCCESS || wrote != 4.0) {
            fprintf(stderr, "witness update h=%g\n", wrote);
            return 23;
        }
        double at = RGMIN_HESSIAN_CURVATURE_FLOOR;
        double eye_at[4] = {1.0, 0.0, 0.0, 1.0};
        double y_at[2] = {at, 0.0};
        if (rgmin_bfgs_hessian_update(2, eye_at, axis, y_at) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
            eye_at[0] != 1.0) {
            fprintf(stderr, "header floor was accepted\n");
            return 24;
        }
    }
    return 0;
}
