"""Validation/rejection of bad input at the pydantic schema boundary -
fast, server-free tests of the constraints mirrored from validate_inputs."""
import pytest

pytest.importorskip("pydantic")

from pydantic import ValidationError

from mcp_server.schemas import (
    ImpliedVolInput,
    PortfolioGreeksInput,
    PortfolioLeg,
    PriceOptionInput,
    ScenarioAnalysisInput,
    ScenarioBase,
    ScenarioShocks,
)

VALID = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, kind="call")


def test_price_option_input_accepts_valid():
    PriceOptionInput(**VALID)


@pytest.mark.parametrize("bad", [
    dict(S=-1), dict(S=0), dict(K=0), dict(T=0), dict(T=-1),
    dict(sigma=0), dict(sigma=-0.1), dict(r=-0.01), dict(q=-0.01),
    dict(kind="straddle"), dict(style="bermudan"),
])
def test_price_option_input_rejects_invalid(bad):
    kw = dict(VALID)
    kw.update(bad)
    with pytest.raises(ValidationError):
        PriceOptionInput(**kw)


def test_price_option_defaults():
    inp = PriceOptionInput(**VALID)
    assert inp.method == "auto"
    assert inp.style == "european"
    assert inp.verify == "fast"
    assert inp.steps == 1000
    assert inp.n_paths == 100_000


def test_implied_vol_input_requires_positive_price():
    with pytest.raises(ValidationError):
        ImpliedVolInput(price=0.0, S=100, K=100, T=1.0, r=0.05)
    with pytest.raises(ValidationError):
        ImpliedVolInput(price=-5.0, S=100, K=100, T=1.0, r=0.05)
    ImpliedVolInput(price=5.0, S=100, K=100, T=1.0, r=0.05)


def test_scenario_shocks_requires_at_least_one_axis():
    with pytest.raises(ValidationError):
        ScenarioShocks()
    with pytest.raises(ValidationError):
        ScenarioShocks(spot_pct=[], vol_abs=None, rate_bp=None, days_forward=None)
    ScenarioShocks(spot_pct=[-10, 0, 10])


def test_scenario_analysis_input_wires_together():
    base = ScenarioBase(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
    shocks = ScenarioShocks(spot_pct=[-5, 5])
    inp = ScenarioAnalysisInput(base=base, shocks=shocks)
    assert inp.max_points == 400
    assert inp.method == "auto"


def test_portfolio_leg_requires_positive_S_K_T_sigma():
    with pytest.raises(ValidationError):
        PortfolioLeg(underlying="SPY", S=-1, K=100, T=1, r=0.05, sigma=0.2, quantity=1)


def test_portfolio_greeks_input_requires_at_least_one_position():
    with pytest.raises(ValidationError):
        PortfolioGreeksInput(positions=[])


def test_portfolio_greeks_input_accepts_valid_leg():
    leg = PortfolioLeg(underlying="SPY", S=450, K=460, T=0.1, r=0.05, sigma=0.15,
                        kind="call", quantity=-1)
    inp = PortfolioGreeksInput(positions=[leg])
    assert inp.positions[0].underlying == "SPY"
    assert inp.verify == "fast"
