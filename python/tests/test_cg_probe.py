"""Opt-in secant probe on a nonlinear CG session."""

from __future__ import annotations

import math

import pytest

from rgmin._maturin import Session


def well(x):
    r2 = sum(v * v for v in x)
    value = -0.5 * r2 + 0.25 * r2 * r2
    grad = [v * (r2 - 1.0) for v in x]
    return value, grad


def _one_well_step(cg_probe):
    calls = {"n": 0}

    def counted(x):
        calls["n"] += 1
        return well(x)

    # At istep 0.2 the line search spends one more evaluation than the
    # probe. Both paths still stop at x[0] = 0.3.
    kwargs = {"istep": 0.2}
    if cg_probe is not None:
        kwargs["cg_probe"] = cg_probe
    session = Session("polak_ribiere", 3, **kwargs)
    x, _value, _grad_norm = session.step([0.1, 0.0, 0.0], counted)
    return x, calls["n"]


def test_negative_curvature_takes_the_default_atom_cap():
    x, probed = _one_well_step(0.01)
    _plain, unset = _one_well_step(None)
    assert abs(x[0] - 0.3) < 1e-8
    assert abs(x[1]) < 1e-12
    assert abs(x[2]) < 1e-12
    assert probed != unset


def test_zero_probe_matches_the_line_search():
    _plain, unset = _one_well_step(None)
    _cleared, cleared = _one_well_step(0.0)
    assert cleared == unset


def test_a_bad_probe_length_is_rejected():
    for length in (-0.01, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="cg_probe"):
            Session("polak_ribiere", 2, cg_probe=length)


def test_probe_is_refused_off_conjugate_gradients():
    with pytest.raises(ValueError, match="cg_probe"):
        Session("lbfgs", 2, cg_probe=0.01)
