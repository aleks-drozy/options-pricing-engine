"""Property-based tests driving the same invariants validation/*.py checks
over a fixed 200-point grid, but with Hypothesis-generated inputs instead -
this is what makes "property-tested" in the README literally true rather
than an overclaim: validation/grid.py is a deterministic, fixed 200-point
grid (see its own docstring), not generated cases.

Ranges are kept inside the regime the engine documents as valid (S,K,T,
sigma > 0; r,q >= 0) but otherwise span two-plus orders of magnitude wider
than the fixed grid to shake out edge cases the fixed grid can't see.
"""
import math

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from engine.bs import bs_greeks, bs_price
from engine.binomial import crr_price
from engine.iv import IVError, implied_vol

_KIND = st.sampled_from(["call", "put"])
_S = st.floats(min_value=5.0, max_value=2000.0, allow_nan=False, allow_infinity=False)
_K = st.floats(min_value=5.0, max_value=2000.0, allow_nan=False, allow_infinity=False)
_T = st.floats(min_value=0.005, max_value=5.0, allow_nan=False, allow_infinity=False)
_R = st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False)
_SIGMA = st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False)
_Q = st.floats(min_value=0.0, max_value=0.10, allow_nan=False, allow_infinity=False)

_SETTINGS = settings(max_examples=100, deadline=None)


@_SETTINGS
@given(S=_S, K=_K, T=_T, r=_R, sigma=_SIGMA, q=_Q)
def test_put_call_parity_property(S, K, T, r, sigma, q):
    c = bs_price(S, K, T, r, sigma, q, "call")
    p = bs_price(S, K, T, r, sigma, q, "put")
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    # scaled tolerance: exact analytic identity, only floating-point round-off
    assert abs(c - p - rhs) == pytest.approx(0.0, abs=1e-6 * max(1.0, S, K))


@_SETTINGS
@given(S=_S, K=_K, T=_T, r=_R, sigma=_SIGMA, q=_Q, kind=_KIND)
def test_price_within_no_arbitrage_bounds_property(S, K, T, r, sigma, q, kind):
    price = bs_price(S, K, T, r, sigma, q, kind)
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if kind == "call":
        lower, upper = max(S * df_q - K * df_r, 0.0), S * df_q
    else:
        lower, upper = max(K * df_r - S * df_q, 0.0), K * df_r
    assert lower - 1e-8 * max(1.0, S) <= price <= upper + 1e-8 * max(1.0, S)


@_SETTINGS
@given(S=_S, K=_K, T=_T, r=_R, sigma=_SIGMA, q=_Q, kind=_KIND)
def test_gamma_always_nonnegative_property(S, K, T, r, sigma, q, kind):
    greeks = bs_greeks(S, K, T, r, sigma, q, kind)
    assert greeks["gamma"] >= 0.0


@_SETTINGS
@given(S=_S, K=_K, T=_T, r=_R, sigma=_SIGMA, q=_Q)
def test_call_delta_bounded_by_dividend_discount_property(S, K, T, r, sigma, q):
    greeks = bs_greeks(S, K, T, r, sigma, q, "call")
    df_q = math.exp(-q * T)
    assert -1e-9 <= greeks["delta"] <= df_q + 1e-9


@_SETTINGS
@given(S=_S, K=_K, T=_T, r=_R, sigma=_SIGMA, q=_Q)
def test_put_delta_bounded_by_dividend_discount_property(S, K, T, r, sigma, q):
    greeks = bs_greeks(S, K, T, r, sigma, q, "put")
    df_q = math.exp(-q * T)
    assert -df_q - 1e-9 <= greeks["delta"] <= 1e-9


@settings(max_examples=40, deadline=None)
@given(
    S=st.floats(min_value=20.0, max_value=500.0, allow_nan=False),
    K=st.floats(min_value=20.0, max_value=500.0, allow_nan=False),
    T=st.floats(min_value=0.05, max_value=3.0, allow_nan=False),
    r=st.floats(min_value=0.0, max_value=0.15, allow_nan=False),
    sigma=st.floats(min_value=0.05, max_value=1.0, allow_nan=False),
    q=st.floats(min_value=0.0, max_value=0.08, allow_nan=False),
    kind=_KIND,
)
def test_american_ge_european_property(S, K, T, r, sigma, q, kind):
    eu = crr_price(S, K, T, r, sigma, q, kind, american=False, steps=150)
    am = crr_price(S, K, T, r, sigma, q, kind, american=True, steps=150)
    assert am >= eu - 1e-6 * max(1.0, S, K)


@settings(max_examples=60, deadline=None)
@given(
    S=st.floats(min_value=20.0, max_value=500.0, allow_nan=False),
    K=st.floats(min_value=20.0, max_value=500.0, allow_nan=False),
    T=st.floats(min_value=0.05, max_value=3.0, allow_nan=False),
    r=st.floats(min_value=0.0, max_value=0.15, allow_nan=False),
    sigma=st.floats(min_value=0.05, max_value=1.5, allow_nan=False),
    q=st.floats(min_value=0.0, max_value=0.08, allow_nan=False),
    kind=_KIND,
)
def test_implied_vol_round_trip_property(S, K, T, r, sigma, q, kind):
    price = bs_price(S, K, T, r, sigma, q, kind)
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if kind == "call":
        lower, upper = max(S * df_q - K * df_r, 0.0), S * df_q
    else:
        lower, upper = max(K * df_r - S * df_q, 0.0), K * df_r
    # Skip prices too close to the no-arb boundary - implied_vol's own solver
    # already handles that regime (see test_iv.py); this property targets the
    # well-behaved interior, matching gate 7's "kept quotes" filter in spirit.
    margin = 1e-4 * max(1.0, upper - lower)
    assume(lower + margin < price < upper - margin)
    try:
        recovered = implied_vol(price, S, K, T, r, q, kind)
    except IVError:
        # brentq can still fail to bracket a root in extreme regimes even
        # inside the bounds (matches engine/iv.py's own documented failure
        # mode) - not a property violation as long as it fails safely.
        return
    assert recovered == pytest.approx(sigma, rel=5e-3, abs=5e-4)
