/* L-BFGS BB2 scale and curvature-span gate through the public header. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rgmin.h"
#include "xts.h"

static int fail(const char *what) {
    fprintf(stderr, "%s\n", what);
    return 1;
}

static int bits_eq(double got, double want) {
    uint64_t a, b;
    memcpy(&a, &got, sizeof a);
    memcpy(&b, &want, sizeof b);
    return a == b;
}

int main(void) {
    double (*scale)(const double *, const double *, size_t, double) = xts_lbfgs_bb2_inverse_scale;
    void (*exclude)(double *, double *, size_t, size_t, size_t) =
        xts_lbfgs_exclude_nonpositive_block;
    if (rgmin_abi_stamp().abi_minor < 75) {
        return fail("abi minor");
    }

    double s[2] = {1.0, 0.0};
    double y[2] = {2.0, 2.0};
    if (!bits_eq(scale(s, y, 2, 0.01), 0.25)) {
        return fail("quarter");
    }
    double neg0 = -0.0;
    if (!bits_eq(rgmin_lbfgs_bb2_inverse_scale(s, y, 0, neg0), neg0)) {
        return fail("n == 0");
    }
    if (!bits_eq(rgmin_lbfgs_bb2_inverse_scale(NULL, y, 2, 0.5), 0.5) ||
        !bits_eq(rgmin_lbfgs_bb2_inverse_scale(y, NULL, 2, 0.5), 0.5)) {
        return fail("null scale");
    }

    double z[2] = {0.0, 0.0};
    if (!bits_eq(scale(z, z, 2, 0.25), 0.25)) {
        return fail("zero");
    }
    double sn[1] = {1.0};
    double yn[1] = {-2.0};
    if (!bits_eq(scale(sn, yn, 1, 0.25), 0.25)) {
        return fail("negative");
    }
    double nan = NAN;
    double snan[2] = {1.0, nan};
    double ones[2] = {1.0, 1.0};
    if (!bits_eq(scale(snan, ones, 2, 0.25), 0.25)) {
        return fail("nan");
    }
    double inf[1] = {INFINITY};
    double one[1] = {1.0};
    double ninf[1] = {-INFINITY};
    if (!bits_eq(scale(inf, one, 1, 0.25), 0.25) || !bits_eq(scale(ninf, one, 1, 0.25), 0.25)) {
        return fail("infinity");
    }
    double big[2] = {1.7976931348623157e+308, 1.7976931348623157e+308};
    if (!bits_eq(scale(big, ones, 2, 0.25), 0.25)) {
        return fail("sum overflow");
    }
    double so[1] = {0x1p1000};
    double yo[1] = {0x1p-100};
    double su[1] = {0x1p-900};
    double yu[1] = {0x1p200};
    if (!bits_eq(scale(so, yo, 1, 0.25), 0.25) || !bits_eq(scale(su, yu, 1, 0.25), 0.25)) {
        return fail("quotient overflow or underflow");
    }
    if (!bits_eq(scale(one, one, SIZE_MAX, 0.25), 0.25)) {
        return fail("huge n");
    }

    double xs[3] = {1.0, -2.0, 3.0};
    double ys[3] = {1.0, 1.0, 4.0};
    exclude(xs, ys, 3, 0, 2);
    if (xs[0] != 0.0 || xs[1] != 0.0 || xs[2] != 3.0 || ys[0] != 0.0 || ys[1] != 0.0 ||
        ys[2] != 4.0) {
        return fail("span");
    }
    double pos_s[2] = {1.0, 2.0};
    double pos_y[2] = {3.0, 4.0};
    double keep_s[2] = {1.0, 2.0};
    double keep_y[2] = {3.0, 4.0};
    exclude(pos_s, pos_y, 2, 0, 2);
    if (memcmp(pos_s, keep_s, sizeof pos_s) != 0 || memcmp(pos_y, keep_y, sizeof pos_y) != 0) {
        return fail("positive span");
    }
    double mz[2] = {-0.0, 4.0};
    double my[2] = {1.0, 5.0};
    exclude(mz, my, 2, 0, 1);
    if (!bits_eq(mz[0], 0.0) || !bits_eq(my[0], 0.0) || mz[1] != 4.0 || my[1] != 5.0) {
        return fail("negative zero");
    }
    double ns[2] = {nan, 1.0};
    double ny[2] = {1.0, 1.0};
    uint64_t nan_bits, after;
    memcpy(&nan_bits, &ns[0], sizeof nan_bits);
    exclude(ns, ny, 2, 0, 2);
    memcpy(&after, &ns[0], sizeof after);
    if (after != nan_bits || ns[1] != 1.0) {
        return fail("nan span");
    }
    double is_[1] = {INFINITY};
    double iy[1] = {1.0};
    exclude(is_, iy, 1, 0, 1);
    if (!isinf(is_[0]) || is_[0] < 0.0) {
        return fail("positive infinity span");
    }
    double nis[1] = {-INFINITY};
    exclude(nis, iy, 1, 0, 1);
    if (!isinf(nis[0]) || nis[0] > 0.0) {
        return fail("negative infinity span");
    }
    double ov[2] = {1.7976931348623157e+308, 1.7976931348623157e+308};
    double oy[2] = {-1.0, -1.0};
    exclude(ov, oy, 2, 0, 2);
    if (ov[0] != 1.7976931348623157e+308 || oy[0] != -1.0) {
        return fail("negative overflow");
    }
    double bad[2] = {1.0, -1.0};
    double bady[2] = {1.0, 1.0};
    exclude(bad, bady, 2, 1, 2);
    exclude(bad, bady, 2, 0, 0);
    exclude(bad, bady, 2, SIZE_MAX, 1);
    exclude(NULL, bad, 2, 0, 1);
    exclude(bad, NULL, 2, 0, 1);
    if (bad[0] != 1.0 || bad[1] != -1.0 || bady[0] != 1.0 || bady[1] != 1.0) {
        return fail("bad span");
    }
    double same[2] = {1.0, -3.0};
    rgmin_lbfgs_exclude_nonpositive_block(same, same, 2, 0, 2);
    if (same[0] != 1.0 || same[1] != -3.0) {
        return fail("aliased positive span");
    }
    double overlap[3] = {1.0, -0.5, 2.0};
    rgmin_lbfgs_exclude_nonpositive_block(overlap, overlap + 1, 2, 0, 2);
    if (overlap[0] != 0.0 || overlap[1] != 0.0 || overlap[2] != 0.0) {
        return fail("overlapping span");
    }
    double kept_overlap[3] = {1.0, 2.0, 3.0};
    rgmin_lbfgs_exclude_nonpositive_block(kept_overlap, kept_overlap + 1, 2, 0, 2);
    if (kept_overlap[0] != 1.0 || kept_overlap[1] != 2.0 || kept_overlap[2] != 3.0) {
        return fail("overlapping positive span");
    }
    double zeros[2] = {0.0, 0.0};
    exclude(zeros, zeros, 2, 0, 2);
    if (zeros[0] != 0.0 || zeros[1] != 0.0) {
        return fail("aliased zero span");
    }
    double hs[2] = {1.0, -1.0};
    double hy[2] = {1.0, 1.0};
    exclude(hs, hy, SIZE_MAX, 0, 2);
    if (hs[0] != 0.0 || hs[1] != 0.0 || hy[0] != 0.0 || hy[1] != 0.0) {
        return fail("huge n span");
    }

    (void)rgmin_lbfgs_pairs_create(0, 4);
    char saved[256];
    snprintf(saved, sizeof saved, "%s", rgmin_last_error());
    (void)scale(s, y, 2, 0.01);
    exclude(xs, ys, 3, 0, 0);
    if (strcmp(rgmin_last_error(), saved) != 0) {
        return fail("last_error");
    }
    return 0;
}
