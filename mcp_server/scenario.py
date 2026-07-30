"""Shock-grid repricing for scenario_analysis.

Cartesian product of whichever shock axes are supplied (spot_pct, vol_abs,
rate_bp, days_forward), capped at max_points. days_forward shifts T and
CLAMPS AT EXPIRY rather than throwing - engine.bs.validate_inputs raises on
T<=0, so a naive T = base.T - days/365 would blow up the whole grid the
moment an agent asks "3 years forward" on a 30-day option. The clamp is
explicit (a floor just above zero) and reported per grid point via
`expiry_clamped`.
"""
from __future__ import annotations

import itertools

from engine.bs import bs_greeks, bs_price
from engine.binomial import crr_greeks, crr_price
from engine.montecarlo import mc_price
from mcp_server import verify as verify_mod
from mcp_server.schemas import (
    ScenarioAnalysisInput,
    ScenarioAnalysisOutput,
    ScenarioBasePoint,
    ScenarioGridPoint,
)

_MIN_T = 1e-6  # floor for a clamped expiry, matching the epsilon engine.bs treats as "now"


def _resolve_method(method: str, style: str) -> str:
    if method == "auto":
        return "crr" if style == "american" else "bs"
    if method in ("bs", "mc") and style == "american":
        raise ValueError(
            f"method={method!r} does not support style='american': "
            "engine.bs is European closed-form and engine.montecarlo has no "
            "Longstaff-Schwartz early-exercise regression. Use method='crr' or method='auto'."
        )
    return method


def _price_at(method_used: str, S: float, K: float, T: float, r: float, sigma: float, q: float,
              kind: str, style: str, steps: int, n_paths: int, seed: int) -> float:
    if method_used == "bs":
        return bs_price(S, K, T, r, sigma, q, kind)
    if method_used == "crr":
        return crr_price(S, K, T, r, sigma, q, kind, american=(style == "american"), steps=steps)
    price, _se = mc_price(S, K, T, r, sigma, q, kind, n_paths=n_paths, seed=seed)
    return price


def _greeks_at(method_used: str, S: float, K: float, T: float, r: float, sigma: float, q: float,
               kind: str, style: str, steps: int) -> dict:
    if method_used == "crr":
        return crr_greeks(S, K, T, r, sigma, q, kind, american=(style == "american"), steps=steps)
    return bs_greeks(S, K, T, r, sigma, q, kind)


def build_scenario_analysis(inp: ScenarioAnalysisInput) -> ScenarioAnalysisOutput:
    base = inp.base
    shocks = inp.shocks
    method_used = _resolve_method(inp.method, base.style)
    greeks_method_used = "crr" if base.style == "american" else "bs"

    base_price = _price_at(method_used, base.S, base.K, base.T, base.r, base.sigma, base.q,
                            base.kind, base.style, inp.steps, inp.n_paths, seed=0)
    base_greeks = _greeks_at(greeks_method_used, base.S, base.K, base.T, base.r, base.sigma, base.q,
                              base.kind, base.style, inp.steps)

    axes: dict[str, list] = {}
    if shocks.spot_pct:
        axes["spot_pct"] = shocks.spot_pct
    if shocks.vol_abs:
        axes["vol_abs"] = shocks.vol_abs
    if shocks.rate_bp:
        axes["rate_bp"] = shocks.rate_bp
    if shocks.days_forward:
        axes["days_forward"] = shocks.days_forward

    dims = list(axes.keys())
    combos = list(itertools.product(*(axes[d] for d in dims))) if dims else []
    truncated = len(combos) > inp.max_points
    if truncated:
        combos = combos[: inp.max_points]

    entry_price = inp.position.entry_price if inp.position.entry_price is not None else base_price
    cost_basis = abs(entry_price * inp.position.multiplier * inp.position.quantity)

    grid: list[ScenarioGridPoint] = []
    for combo in combos:
        vals = dict(zip(dims, combo))
        spot_pct = float(vals.get("spot_pct", 0.0))
        vol_abs = float(vals.get("vol_abs", 0.0))
        rate_bp = float(vals.get("rate_bp", 0.0))
        days_forward = int(vals.get("days_forward", 0))

        S_i = base.S * (1.0 + spot_pct / 100.0)
        sigma_i = max(base.sigma + vol_abs, 1e-6)
        r_i = max(base.r + rate_bp / 10_000.0, 0.0)
        T_raw = base.T - days_forward / 365.0
        expiry_clamped = T_raw <= 0.0
        T_i = _MIN_T if expiry_clamped else T_raw

        price_i = _price_at(method_used, S_i, base.K, T_i, r_i, sigma_i, base.q,
                             base.kind, base.style, inp.steps, inp.n_paths, seed=0)
        pnl = (price_i - entry_price) * inp.position.quantity * inp.position.multiplier
        pnl_pct = (pnl / cost_basis * 100.0) if cost_basis > 0 else None

        grid.append(ScenarioGridPoint(
            spot_pct=spot_pct, vol_abs=vol_abs, rate_bp=rate_bp, days_forward=days_forward,
            S=S_i, sigma=sigma_i, r=r_i, T=T_i, expiry_clamped=expiry_clamped,
            price=price_i, pnl=pnl, pnl_pct=pnl_pct,
        ))

    worst = min(grid, key=lambda g: g.pnl) if grid else None
    best = max(grid, key=lambda g: g.pnl) if grid else None

    receipt = verify_mod.compute_receipt(
        inp.verify, S=base.S, K=base.K, T=base.T, r=base.r, sigma=base.sigma, q=base.q,
        kind=base.kind, style=base.style, price=base_price, method_used=method_used,
        steps=inp.steps, n_paths=inp.n_paths,
    )

    return ScenarioAnalysisOutput(
        base=ScenarioBasePoint(price=base_price, greeks=base_greeks),
        grid=grid, worst=worst, best=best, dimensions_varied=dims,
        truncated=truncated, verification=receipt, verification_scope="base point only",
    )
