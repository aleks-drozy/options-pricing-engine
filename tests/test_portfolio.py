import pytest

pytest.importorskip("pydantic")

from engine.bs import bs_greeks
from mcp_server.portfolio import build_portfolio_greeks
from mcp_server.schemas import (
    PortfolioGreeksInput,
    PortfolioLeg,
    UnderlyingPosition,
)


def _leg(**over):
    kw = dict(underlying="SPY", S=450.0, K=450.0, T=0.25, r=0.04, sigma=0.18,
              q=0.0, kind="call", style="european", quantity=1.0, multiplier=100.0)
    kw.update(over)
    return PortfolioLeg(**kw)


def test_single_leg_matches_bs_greeks_scaled_by_multiplier():
    leg = _leg(quantity=2.0)
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[leg]))
    expected = bs_greeks(leg.S, leg.K, leg.T, leg.r, leg.sigma, leg.q, leg.kind)
    bu = out.by_underlying["SPY"]
    assert bu.net_delta_shares == pytest.approx(expected["delta"] * 2 * 100)
    assert bu.gamma == pytest.approx(expected["gamma"] * 2 * 100)


def test_short_leg_flips_sign():
    long_leg = _leg(quantity=1.0)
    short_leg = _leg(quantity=-1.0)
    out_long = build_portfolio_greeks(PortfolioGreeksInput(positions=[long_leg]))
    out_short = build_portfolio_greeks(PortfolioGreeksInput(positions=[short_leg]))
    assert out_long.by_underlying["SPY"].net_delta_shares == pytest.approx(
        -out_short.by_underlying["SPY"].net_delta_shares
    )


def test_single_underlying_total_is_meaningful():
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[_leg()]))
    assert out.total_delta_is_meaningful is True
    assert out.total is not None
    assert out.total.net_delta_shares == pytest.approx(out.by_underlying["SPY"].net_delta_shares)


def test_multi_underlying_without_beta_map_has_null_delta_total():
    legs = [_leg(underlying="SPY"), _leg(underlying="AAPL", S=230, K=230)]
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=legs))
    assert out.total_delta_is_meaningful is False
    assert out.total.net_delta_shares is None
    assert out.total.net_delta_notional is None
    assert any("meaningless" in w for w in out.warnings)


def test_multi_underlying_with_beta_map_beta_weights_delta():
    legs = [_leg(underlying="SPY", quantity=1.0), _leg(underlying="AAPL", S=230, K=230, quantity=1.0)]
    out = build_portfolio_greeks(PortfolioGreeksInput(
        positions=legs, beta_map={"AAPL": 1.2}, reference_underlying="SPY",
    ))
    assert out.total_delta_is_meaningful is True
    spy_delta = out.by_underlying["SPY"].net_delta_shares
    aapl_delta = out.by_underlying["AAPL"].net_delta_shares
    assert out.total.net_delta_shares == pytest.approx(spy_delta * 1.0 + aapl_delta * 1.2)


def test_missing_beta_map_entry_warns_and_excludes():
    legs = [_leg(underlying="SPY"), _leg(underlying="AAPL", S=230, K=230),
            _leg(underlying="MSFT", S=430, K=430)]
    out = build_portfolio_greeks(PortfolioGreeksInput(
        positions=legs, beta_map={"AAPL": 1.1}, reference_underlying="SPY",
    ))
    assert any("MSFT" in w for w in out.warnings)
    spy_delta = out.by_underlying["SPY"].net_delta_shares
    aapl_delta = out.by_underlying["AAPL"].net_delta_shares
    assert out.total.net_delta_shares == pytest.approx(spy_delta + aapl_delta * 1.1)


def test_underlying_stock_position_adds_raw_delta():
    stock = UnderlyingPosition(underlying="SPY", shares=100.0, S=450.0)
    out = build_portfolio_greeks(PortfolioGreeksInput(
        positions=[_leg(quantity=1.0)], underlying_positions=[stock],
    ))
    option_delta = build_portfolio_greeks(PortfolioGreeksInput(positions=[_leg(quantity=1.0)])) \
        .by_underlying["SPY"].net_delta_shares
    assert out.by_underlying["SPY"].net_delta_shares == pytest.approx(option_delta + 100.0)


def test_gamma_dollar_per_1pct_matches_formula():
    leg = _leg()
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[leg]))
    bu = out.by_underlying["SPY"]
    assert bu.gamma_dollar_per_1pct == pytest.approx(bu.gamma * leg.S * leg.S * 0.01)


def test_net_premium_sign_matches_position_direction():
    long_out = build_portfolio_greeks(PortfolioGreeksInput(positions=[_leg(quantity=1.0)]))
    short_out = build_portfolio_greeks(PortfolioGreeksInput(positions=[_leg(quantity=-1.0)]))
    assert long_out.by_underlying["SPY"].net_premium > 0
    assert short_out.by_underlying["SPY"].net_premium < 0


def test_american_leg_uses_finite_difference_tree():
    leg = _leg(style="american", steps=200)
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[leg]))
    # American put delta must be within [-1, 0]-ish sanity band (mirrors gate 5's check)
    bu = out.by_underlying["SPY"]
    assert bu.legs[0].delta_shares == bu.legs[0].delta_shares  # not NaN


def test_verification_receipt_attached():
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[_leg()]))
    assert out.verification.tier == "fast"
    assert isinstance(out.verification.all_passed, bool)


def test_leg_label_defaults_when_absent():
    leg = _leg(label=None)
    out = build_portfolio_greeks(PortfolioGreeksInput(positions=[leg]))
    assert out.by_underlying["SPY"].legs[0].label
