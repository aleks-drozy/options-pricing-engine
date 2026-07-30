import pytest

pytest.importorskip("pydantic")

from engine.bs import bs_price
from mcp_server.scenario import build_scenario_analysis
from mcp_server.schemas import (
    ScenarioAnalysisInput,
    ScenarioBase,
    ScenarioPosition,
    ScenarioShocks,
)

BASE = ScenarioBase(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.2, q=0.0, kind="call")


def test_single_axis_grid_size_matches_shock_list():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(spot_pct=[-10, -5, 0, 5, 10]))
    out = build_scenario_analysis(inp)
    assert len(out.grid) == 5
    assert out.dimensions_varied == ["spot_pct"]
    assert out.truncated is False


def test_cartesian_product_across_two_axes():
    inp = ScenarioAnalysisInput(
        base=BASE, shocks=ScenarioShocks(spot_pct=[-10, 0, 10], vol_abs=[-0.05, 0.05]),
    )
    out = build_scenario_analysis(inp)
    assert len(out.grid) == 3 * 2
    assert set(out.dimensions_varied) == {"spot_pct", "vol_abs"}


def test_truncation_respects_max_points():
    inp = ScenarioAnalysisInput(
        base=BASE, shocks=ScenarioShocks(spot_pct=list(range(-20, 21))),  # 41 points
        max_points=10,
    )
    out = build_scenario_analysis(inp)
    assert len(out.grid) == 10
    assert out.truncated is True


def test_spot_pct_shock_scales_S_correctly():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(spot_pct=[10.0]))
    out = build_scenario_analysis(inp)
    assert out.grid[0].S == pytest.approx(110.0)


def test_grid_point_price_matches_bs_price_directly():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(vol_abs=[0.05]))
    out = build_scenario_analysis(inp)
    point = out.grid[0]
    expected = bs_price(point.S, BASE.K, point.T, point.r, point.sigma, BASE.q, BASE.kind)
    assert point.price == pytest.approx(expected)


def test_expiry_clamps_instead_of_raising():
    short_base = ScenarioBase(S=100, K=100, T=0.02, r=0.05, sigma=0.2)  # ~7 days to expiry
    inp = ScenarioAnalysisInput(base=short_base, shocks=ScenarioShocks(days_forward=[30]))
    out = build_scenario_analysis(inp)  # must not raise
    assert out.grid[0].expiry_clamped is True
    assert out.grid[0].T > 0


def test_days_forward_within_expiry_not_clamped():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(days_forward=[10]))
    out = build_scenario_analysis(inp)
    assert out.grid[0].expiry_clamped is False
    assert out.grid[0].T == pytest.approx(BASE.T - 10 / 365.0)


def test_worst_and_best_by_pnl():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(spot_pct=[-20, -10, 0, 10, 20]),
                                 position=ScenarioPosition(quantity=1.0))
    out = build_scenario_analysis(inp)
    pnls = [g.pnl for g in out.grid]
    assert out.worst.pnl == min(pnls)
    assert out.best.pnl == max(pnls)


def test_short_position_flips_worst_and_best():
    long_out = build_scenario_analysis(ScenarioAnalysisInput(
        base=BASE, shocks=ScenarioShocks(spot_pct=[-10, 10]), position=ScenarioPosition(quantity=1.0),
    ))
    short_out = build_scenario_analysis(ScenarioAnalysisInput(
        base=BASE, shocks=ScenarioShocks(spot_pct=[-10, 10]), position=ScenarioPosition(quantity=-1.0),
    ))
    assert long_out.worst.spot_pct == short_out.best.spot_pct


def test_method_auto_routes_to_crr_for_american_style():
    american_base = ScenarioBase(S=100, K=100, T=0.5, r=0.05, sigma=0.2, style="american")
    inp = ScenarioAnalysisInput(base=american_base, shocks=ScenarioShocks(spot_pct=[-5, 5]), steps=100)
    out = build_scenario_analysis(inp)  # must not raise; american tree used under the hood
    assert len(out.grid) == 2


def test_bs_method_rejects_american_style():
    american_base = ScenarioBase(S=100, K=100, T=0.5, r=0.05, sigma=0.2, style="american")
    inp = ScenarioAnalysisInput(base=american_base, shocks=ScenarioShocks(spot_pct=[5]), method="bs")
    with pytest.raises(ValueError):
        build_scenario_analysis(inp)


def test_base_point_included_with_greeks():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(spot_pct=[0.0]))
    out = build_scenario_analysis(inp)
    assert out.base.price == pytest.approx(bs_price(BASE.S, BASE.K, BASE.T, BASE.r, BASE.sigma, BASE.q, BASE.kind))
    assert set(out.base.greeks.keys()) == {"delta", "gamma", "vega", "theta", "rho"}


def test_verification_receipt_on_base_point():
    inp = ScenarioAnalysisInput(base=BASE, shocks=ScenarioShocks(spot_pct=[0.0]), verify="full")
    out = build_scenario_analysis(inp)
    assert out.verification.tier == "full"
    names = {c.name for c in out.verification.checks}
    assert "cross_method_agreement" in names
