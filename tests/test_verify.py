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
