"""In-process tool calls via MCPServer.call_tool - fast, no transport layer.

MCPServer.call_tool raises the tool's exception directly wrapped in a
mcp.server.mcpserver.exceptions.ToolError (verified against mcp==2.0.0),
unlike a full client/session round trip which turns it into an
is_error=True result - see test_mcp_protocol.py for that path.
"""
import asyncio

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError

from mcp_server.server import server


def _call(name, args):
    return asyncio.run(server.call_tool(name, args))


def test_price_option_bs_default():
    r = _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2})
    sc = r.structured_content
    assert sc["method_used"] == "bs"
    assert sc["price"] == pytest.approx(10.450583572185565, rel=1e-9)
    assert sc["verification"]["all_passed"] is True


def test_price_option_american_routes_to_crr():
    r = _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2, "style": "american"})
    assert r.structured_content["method_used"] == "crr"


def test_price_option_mc_reports_std_error():
    r = _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2,
                                "method": "mc", "n_paths": 20_000, "seed": 1})
    sc = r.structured_content
    assert sc["method_used"] == "mc"
    assert sc["std_error"] is not None
    assert sc["std_error"] > 0


def test_price_option_mc_rejects_american():
    with pytest.raises(ToolError, match="does not support style='american'"):
        _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2,
                                "method": "mc", "style": "american"})


def test_price_option_bs_rejects_american():
    with pytest.raises(ToolError, match="does not support style='american'"):
        _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2,
                                "method": "bs", "style": "american"})


def test_price_option_verify_full_populates_cross_method():
    r = _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2, "verify": "full"})
    sc = r.structured_content
    assert sc["cross_method"] is not None
    assert sc["cross_method"]["max_spread"] >= 0


def test_price_option_verify_off_skips_checks():
    r = _call("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2, "verify": "off"})
    sc = r.structured_content
    assert sc["verification"]["checks"] == []
    assert sc["cross_method"] is None


def test_price_option_rejects_negative_spot():
    with pytest.raises(ToolError):
        _call("price_option", {"S": -100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2})


def test_compute_greeks_returns_both_unit_conventions():
    r = _call("compute_greeks", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2})
    sc = r.structured_content
    assert sc["greeks"]["vega"] == pytest.approx(sc["conventional"]["vega_per_vol_point"] * 100, rel=1e-9)
    assert sc["greeks"]["theta"] == pytest.approx(sc["conventional"]["theta_per_day"] * 365, rel=1e-9)
    assert sc["greeks"]["rho"] == pytest.approx(sc["conventional"]["rho_per_bp"] * 1e4, rel=1e-9)


def test_compute_greeks_american_flags_finite_difference():
    r = _call("compute_greeks", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2, "style": "american"})
    sc = r.structured_content
    assert sc["method_used"] == "crr"
    assert sc["finite_difference"] is True


def test_compute_greeks_bs_rejects_american():
    with pytest.raises(ToolError, match="does not support style='american'"):
        _call("compute_greeks", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2,
                                  "method": "bs", "style": "american"})


def test_implied_vol_round_trip_ok():
    r = _call("implied_vol", {"price": 10.450583572185565, "S": 100, "K": 100, "T": 1.0, "r": 0.05})
    sc = r.structured_content
    assert sc["status"] == "ok"
    assert sc["implied_vol"] == pytest.approx(0.2, abs=1e-5)
    assert sc["reprice_error"] < 1e-6


def test_implied_vol_outside_bounds_returns_data_not_exception():
    r = _call("implied_vol", {"price": 1000.0, "S": 100, "K": 100, "T": 1.0, "r": 0.05})
    sc = r.structured_content
    assert sc["status"] == "outside_no_arb_bounds"
    assert sc["implied_vol"] is None
    assert sc["bounds"]["lower"] >= 0
    assert sc["bounds"]["upper"] > 0


def test_implied_vol_no_root_status_is_pinned_to_ivnorooterror(monkeypatch):
    """status='no_root' must be triggered by (and only by) engine.iv raising
    IVNoRootError - pin the trigger with isinstance, not string matching."""
    from engine.iv import IVNoRootError
    from mcp_server import server as server_mod

    def fake_iv(*args, **kwargs):
        raise IVNoRootError("no root in [0.0001, 5.0]: forced for test")

    monkeypatch.setattr(server_mod, "engine_implied_vol", fake_iv)
    r = _call("implied_vol", {"price": 10.450583572185565, "S": 100, "K": 100, "T": 1.0, "r": 0.05})
    sc = r.structured_content
    assert sc["status"] == "no_root"
    assert sc["implied_vol"] is None
    assert sc["reprice_error"] is None


def test_implied_vol_reprice_check_failed_surfaces_real_residual(monkeypatch):
    """status='reprice_check_failed' must be triggered by (and only by)
    engine.iv raising IVRepriceError, and reprice_error must be the actual
    residual carried on the exception - not None."""
    from engine.iv import IVRepriceError
    from mcp_server import server as server_mod

    def fake_iv(*args, **kwargs):
        raise IVRepriceError("re-price check failed: residual=1.230e-03", residual=1.23e-3)

    monkeypatch.setattr(server_mod, "engine_implied_vol", fake_iv)
    r = _call("implied_vol", {"price": 10.450583572185565, "S": 100, "K": 100, "T": 1.0, "r": 0.05})
    sc = r.structured_content
    assert sc["status"] == "reprice_check_failed"
    assert sc["implied_vol"] is None
    assert sc["reprice_error"] == pytest.approx(1.23e-3)


def test_scenario_analysis_grid_shape():
    r = _call("scenario_analysis", {
        "base": {"S": 100, "K": 100, "T": 0.5, "r": 0.05, "sigma": 0.2},
        "shocks": {"spot_pct": [-10, 0, 10]},
    })
    sc = r.structured_content
    assert len(sc["grid"]) == 3
    assert sc["dimensions_varied"] == ["spot_pct"]


def test_scenario_analysis_requires_at_least_one_shock_axis():
    with pytest.raises(ToolError):
        _call("scenario_analysis", {
            "base": {"S": 100, "K": 100, "T": 0.5, "r": 0.05, "sigma": 0.2},
            "shocks": {},
        })


def test_portfolio_greeks_single_leg():
    r = _call("portfolio_greeks", {
        "positions": [{"underlying": "SPY", "S": 450, "K": 450, "T": 0.25, "r": 0.04,
                       "sigma": 0.18, "kind": "call", "quantity": 1}],
    })
    sc = r.structured_content
    assert "SPY" in sc["by_underlying"]
    assert sc["total_delta_is_meaningful"] is True


def test_portfolio_greeks_requires_at_least_one_position():
    with pytest.raises(ToolError):
        _call("portfolio_greeks", {"positions": []})
