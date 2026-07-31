"""Receipt has teeth: a deliberately broken pricer must flip all_passed to False.

A verification layer that has never caught anything is decoration - these
tests monkeypatch the underlying pricers with a broken implementation and
assert the receipt actually notices.
"""
import math

import pytest

pytest.importorskip("pydantic")

from mcp_server import verify

BASE = dict(S=100.0, K=95.0, T=0.5, r=0.03, sigma=0.25, q=0.02, kind="call")


def test_off_tier_runs_no_checks():
    receipt = verify.compute_receipt("off", **BASE)
    assert receipt.tier == "off"
    assert receipt.checks == []
    # all_passed must be None (not vacuously True) when nothing was checked -
    # all() over an empty list is True, which would misreport "all passed".
    assert receipt.all_passed is None


def test_fast_tier_passes_on_correct_pricer():
    receipt = verify.compute_receipt("fast", **BASE)
    assert receipt.tier == "fast"
    assert receipt.all_passed is True
    names = {c.name for c in receipt.checks}
    assert "put_call_parity" in names
    assert "no_arb_bounds" in names
    # full-only checks must not run at fast tier
    assert "cross_method_agreement" not in names


def test_full_tier_adds_cross_method_check():
    receipt = verify.compute_receipt("full", **BASE)
    names = {c.name for c in receipt.checks}
    assert "cross_method_agreement" in names
    assert receipt.all_passed is True


def test_broken_bs_price_fails_put_call_parity(monkeypatch):
    """Drop the e^(-qT) dividend discount factor from bs_price - parity must break
    for any q > 0 parameter set (BASE has q=0.02)."""

    def broken_bs_price(S, K, T, r, sigma, q=0.0, kind="call"):
        from engine.bs import d1_d2, _norm_cdf
        d1, d2 = d1_d2(S, K, T, r, sigma, q)
        df_r = math.exp(-r * T)
        if kind == "call":
            return S * _norm_cdf(d1) - K * df_r * _norm_cdf(d2)  # missing df_q
        return K * df_r * _norm_cdf(-d2) - S * _norm_cdf(-d1)

    monkeypatch.setattr(verify, "bs_price", broken_bs_price)
    receipt = verify.compute_receipt("fast", **BASE)
    parity = next(c for c in receipt.checks if c.name == "put_call_parity")
    assert parity.passed is False
    assert receipt.all_passed is False


def test_broken_bs_price_does_not_fail_when_q_is_zero(monkeypatch):
    """Sanity: the same broken pricer is invisible when q=0 (df_q == 1), proving
    the test above is exercising the actual bug and not something else."""

    def broken_bs_price(S, K, T, r, sigma, q=0.0, kind="call"):
        from engine.bs import d1_d2, _norm_cdf
        d1, d2 = d1_d2(S, K, T, r, sigma, q)
        df_r = math.exp(-r * T)
        if kind == "call":
            return S * _norm_cdf(d1) - K * df_r * _norm_cdf(d2)
        return K * df_r * _norm_cdf(-d2) - S * _norm_cdf(-d1)

    monkeypatch.setattr(verify, "bs_price", broken_bs_price)
    zero_q = {**BASE, "q": 0.0}
    receipt = verify.compute_receipt("fast", **zero_q)
    parity = next(c for c in receipt.checks if c.name == "put_call_parity")
    assert parity.passed is True


def test_broken_crr_price_fails_cross_method_agreement(monkeypatch):
    """Break crr_price so it wildly overprices; the full-tier cross-method check
    must catch the disagreement with bs_price."""
    from engine.binomial import crr_price as real_crr_price

    def broken_crr_price(*args, **kwargs):
        return real_crr_price(*args, **kwargs) * 2.0

    monkeypatch.setattr(verify, "crr_price", broken_crr_price)
    receipt = verify.compute_receipt("full", **BASE)
    cross = next(c for c in receipt.checks if c.name == "cross_method_agreement")
    assert cross.passed is False
    assert receipt.all_passed is False


def test_american_ge_european_check_present_for_american_style():
    receipt = verify.compute_receipt("fast", **{**BASE, "style": "american"})
    names = {c.name for c in receipt.checks}
    assert "american_ge_european" in names


def test_american_ge_european_absent_for_european_style():
    receipt = verify.compute_receipt("fast", **{**BASE, "style": "european"})
    names = {c.name for c in receipt.checks}
    assert "american_ge_european" not in names


def test_american_ge_european_fails_when_violated(monkeypatch):
    """Break crr_price for American exercise so it returns less than the
    European price; the gate-6-style check must catch it."""
    from engine.binomial import crr_price as real_crr_price

    def broken_crr_price(*args, **kwargs):
        val = real_crr_price(*args, **kwargs)
        if kwargs.get("american"):
            return val * 0.5
        return val

    monkeypatch.setattr(verify, "crr_price", broken_crr_price)
    receipt = verify.compute_receipt("fast", **{**BASE, "style": "american"})
    check = next(c for c in receipt.checks if c.name == "american_ge_european")
    assert check.passed is False
    assert receipt.all_passed is False


def test_mc_standard_error_check_only_when_mc_used():
    receipt = verify.compute_receipt("fast", **BASE, method_used="bs")
    assert "mc_standard_error" not in {c.name for c in receipt.checks}

    receipt = verify.compute_receipt(
        "fast", **BASE, method_used="mc", price=8.0, std_error=0.02
    )
    assert "mc_standard_error" in {c.name for c in receipt.checks}


def test_no_arb_bounds_fails_when_price_outside_bounds():
    # call upper bound is S*e^-qT ~= 99.01; feed an absurd price above it
    receipt = verify.compute_receipt("fast", **BASE, price=1000.0)
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is False
    assert receipt.all_passed is False


def test_no_arb_bounds_passes_for_sane_price():
    price = verify.bs_price(**BASE)
    receipt = verify.compute_receipt("fast", **BASE, price=price)
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is True


def test_american_no_arb_bounds_deep_itm_put_case1():
    """Reproduces the audit's case 1: American deep-ITM put. Old (European)
    upper bound was 100*e^-0.16 = 85.214..., giving a false-positive residual
    of ~9.786 against the correct price of 95.0. New American bounds must
    pass this price outright."""
    from engine.binomial import crr_price

    price = crr_price(S=5.0, K=100.0, T=2.0, r=0.08, sigma=0.2, q=0.0,
                       kind="put", american=True, steps=500)
    assert price == pytest.approx(95.0, abs=0.5)

    receipt = verify.compute_receipt(
        "fast", S=5.0, K=100.0, T=2.0, r=0.08, sigma=0.2, q=0.0,
        kind="put", style="american", price=price,
    )
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is True
    assert receipt.all_passed is True


def test_american_no_arb_bounds_deep_itm_put_case2():
    """Reproduces the audit's case 2: same shape, different parameters. Old
    upper bound was ~74.08, below the correct price of 80.0."""
    from engine.binomial import crr_price

    price = crr_price(S=20.0, K=100.0, T=3.0, r=0.10, sigma=0.25, q=0.0,
                       kind="put", american=True, steps=500)
    assert price == pytest.approx(80.0, abs=0.5)

    receipt = verify.compute_receipt(
        "fast", S=20.0, K=100.0, T=3.0, r=0.10, sigma=0.25, q=0.0,
        kind="put", style="american", price=price,
    )
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is True
    assert receipt.all_passed is True


def test_american_no_arb_bounds_catches_genuinely_broken_price():
    """Negative regression: 84.0 sits strictly inside the OLD (European)
    bounds of (80.214, 85.214) for this shape, so the old check would have
    passed a genuinely-broken American put price (84.0 < intrinsic 95.0 -
    e.g. a pricer that half-forgets early exercise). The new American bounds
    (intrinsic lower = 95.0) must catch it with residual = 95.0 - 84.0 = 11.0.
    Assert on the named check (not just all_passed) so the failure is
    provably from no_arb_bounds and not american_ge_european (which uses the
    real tree and passes here)."""
    receipt = verify.compute_receipt(
        "fast", S=5.0, K=100.0, T=2.0, r=0.08, sigma=0.2, q=0.0,
        kind="put", style="american", price=84.0,
    )
    no_arb = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert no_arb.passed is False
    assert no_arb.residual == pytest.approx(11.0, abs=1e-6)

    am_ge_eu = next(c for c in receipt.checks if c.name == "american_ge_european")
    assert am_ge_eu.passed is True

    assert receipt.all_passed is False


def test_american_call_with_dividends_upper_bound_is_undiscounted():
    """Pins the undiscounted-upper decision: with q=0.5, the old (wrong)
    discounted upper bound S*e^-qT = 36.79 would have failed a correct
    American call price of 95.0 (= S, the new correct upper bound)."""
    from engine.binomial import crr_price

    price = crr_price(S=100.0, K=5.0, T=2.0, r=0.03, sigma=0.2, q=0.5,
                       kind="call", american=True, steps=500)
    assert price == pytest.approx(95.0, abs=0.5)

    receipt = verify.compute_receipt(
        "fast", S=100.0, K=5.0, T=2.0, r=0.03, sigma=0.2, q=0.5,
        kind="call", style="american", price=price,
    )
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is True
    assert check.residual == pytest.approx(0.0, abs=0.5)
    assert receipt.all_passed is True


def test_american_no_arb_bounds_fallback_uses_crr_not_bs():
    """Guards the trap in the plan: compute_greeks/portfolio_greeks call
    compute_receipt without a `price`. The fallback must branch to
    crr_price(american=True) for style="american", not bs_price (which
    would be European and wrongly flip deep-ITM American receipts to
    all_passed=False)."""
    receipt = verify.compute_receipt(
        "fast", S=5.0, K=100.0, T=2.0, r=0.08, sigma=0.2, q=0.0,
        kind="put", style="american",
    )
    check = next(c for c in receipt.checks if c.name == "no_arb_bounds")
    assert check.passed is True


def test_elapsed_ms_recorded():
    receipt = verify.compute_receipt("fast", **BASE)
    assert receipt.elapsed_ms >= 0.0


def test_receipt_check_has_required_fields():
    receipt = verify.compute_receipt("fast", **BASE)
    for check in receipt.checks:
        assert isinstance(check.name, str)
        assert isinstance(check.passed, bool)
        assert isinstance(check.residual, float)
        assert isinstance(check.tolerance, float)
        assert isinstance(check.detail, str)


def test_iv_receipt_off_tier_all_passed_is_none():
    receipt = verify.iv_receipt("off", S=100.0, price=10.0, lower=0.0, upper=100.0)
    assert receipt.checks == []
    assert receipt.all_passed is None


def test_iv_receipt_reports_executed_tier_not_requested():
    """implied_vol has no full-tier-only check, so a requested tier='full'
    must be reported back as 'fast' (what actually ran) rather than echoing
    the request - a mismatch there would silently imply cross-method
    agreement was checked when it never runs for implied_vol."""
    fast = verify.iv_receipt("fast", S=100.0, price=10.0, lower=0.0, upper=100.0)
    full = verify.iv_receipt("full", S=100.0, price=10.0, lower=0.0, upper=100.0)
    off = verify.iv_receipt("off", S=100.0, price=10.0, lower=0.0, upper=100.0)

    assert fast.tier == "fast"
    assert full.tier == "fast"
    assert off.tier == "off"
    # the checks actually run are identical regardless of what was requested
    assert [c.name for c in fast.checks] == [c.name for c in full.checks]
