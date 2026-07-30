"""Portfolio Greeks aggregation, grouped by underlying.

The correctness point most competitors miss: Greeks are only additive
WITHIN a single underlying. Summing SPY delta and AAPL delta is meaningless
unless the deltas are put on a common footing (beta-weighting). So this
module aggregates per underlying first, and only produces a cross-underlying
`total` when it is well-defined: exactly one underlying, or a beta_map +
reference_underlying was supplied.
"""
from __future__ import annotations

from collections import defaultdict

from engine.bs import bs_greeks, bs_price
from engine.binomial import crr_greeks, crr_price
from mcp_server import verify as verify_mod
from mcp_server.schemas import (
    LegContribution,
    PortfolioGreeksInput,
    PortfolioGreeksOutput,
    PortfolioLeg,
    PortfolioTotal,
    UnderlyingGreeks,
)
from mcp_server.units import gamma_dollar_per_1pct, rho_per_bp, theta_per_day, vega_per_vol_point

_SPOT_MISMATCH_TOL = 1e-6


def _price_and_greeks(leg: PortfolioLeg) -> tuple[float, dict]:
    if leg.style == "american":
        price = crr_price(leg.S, leg.K, leg.T, leg.r, leg.sigma, leg.q, leg.kind,
                           american=True, steps=leg.steps)
        greeks = crr_greeks(leg.S, leg.K, leg.T, leg.r, leg.sigma, leg.q, leg.kind,
                             american=True, steps=leg.steps)
    else:
        price = bs_price(leg.S, leg.K, leg.T, leg.r, leg.sigma, leg.q, leg.kind)
        greeks = bs_greeks(leg.S, leg.K, leg.T, leg.r, leg.sigma, leg.q, leg.kind)
    return price, greeks


def build_portfolio_greeks(inp: PortfolioGreeksInput) -> PortfolioGreeksOutput:
    warnings: list[str] = []
    raw: dict[str, dict] = defaultdict(lambda: {
        "net_delta_shares": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0,
        "rho": 0.0, "net_premium": 0.0, "legs": [], "spot": None,
    })

    for leg in inp.positions:
        price, greeks = _price_and_greeks(leg)
        signed = leg.quantity * leg.multiplier
        entry = raw[leg.underlying]
        if entry["spot"] is not None and abs(entry["spot"] - leg.S) > _SPOT_MISMATCH_TOL:
            warnings.append(
                f"{leg.underlying!r} legs disagree on spot S "
                f"({entry['spot']} vs {leg.S}) - using the latest value for notional conversions"
            )
        entry["spot"] = leg.S
        entry["net_delta_shares"] += greeks["delta"] * signed
        entry["gamma"] += greeks["gamma"] * signed
        entry["vega"] += greeks["vega"] * signed
        entry["theta"] += greeks["theta"] * signed
        entry["rho"] += greeks["rho"] * signed
        entry["net_premium"] += price * signed
        label = leg.label or f"{leg.underlying} {leg.kind} K={leg.K:g} T={leg.T:.3f}"
        entry["legs"].append(LegContribution(
            label=label, delta_shares=greeks["delta"] * signed, gamma=greeks["gamma"] * signed,
            vega=greeks["vega"] * signed, theta=greeks["theta"] * signed, rho=greeks["rho"] * signed,
        ))

    for up in (inp.underlying_positions or []):
        entry = raw[up.underlying]
        if entry["spot"] is not None and abs(entry["spot"] - up.S) > _SPOT_MISMATCH_TOL:
            warnings.append(
                f"{up.underlying!r} stock leg spot ({up.S}) disagrees with option legs "
                f"({entry['spot']}) - using the latest value for notional conversions"
            )
        entry["spot"] = up.S
        entry["net_delta_shares"] += up.shares
        entry["legs"].append(LegContribution(
            label=f"{up.underlying} stock", delta_shares=up.shares,
            gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
        ))

    by_underlying: dict[str, UnderlyingGreeks] = {}
    for ul, e in raw.items():
        S = e["spot"] or 0.0
        by_underlying[ul] = UnderlyingGreeks(
            net_delta_shares=e["net_delta_shares"],
            net_delta_notional=e["net_delta_shares"] * S,
            gamma=e["gamma"],
            gamma_dollar_per_1pct=gamma_dollar_per_1pct(e["gamma"], S),
            vega_per_vol_point=vega_per_vol_point(e["vega"]),
            theta_per_day=theta_per_day(e["theta"]),
            rho_per_bp=rho_per_bp(e["rho"]),
            net_premium=e["net_premium"],
            legs=e["legs"],
        )

    underlyings = list(by_underlying.keys())
    total: PortfolioTotal | None
    total_delta_is_meaningful: bool

    if len(underlyings) == 1:
        bu = by_underlying[underlyings[0]]
        total = PortfolioTotal(
            net_delta_shares=bu.net_delta_shares, net_delta_notional=bu.net_delta_notional,
            gamma=bu.gamma, vega_per_vol_point=bu.vega_per_vol_point,
            theta_per_day=bu.theta_per_day, rho_per_bp=bu.rho_per_bp,
        )
        total_delta_is_meaningful = True
    elif inp.beta_map and inp.reference_underlying:
        missing = [u for u in underlyings
                   if u != inp.reference_underlying and u not in inp.beta_map]
        if missing:
            warnings.append(
                f"beta_map has no entry for {missing}; those underlyings are excluded "
                "from the beta-weighted delta total"
            )
        beta_delta = 0.0
        beta_notional = 0.0
        gamma_sum = vega_sum = theta_sum = rho_sum = 0.0
        for ul, bu in by_underlying.items():
            beta = 1.0 if ul == inp.reference_underlying else inp.beta_map.get(ul)
            gamma_sum += bu.gamma
            vega_sum += bu.vega_per_vol_point
            theta_sum += bu.theta_per_day
            rho_sum += bu.rho_per_bp
            if beta is None:
                continue
            beta_delta += bu.net_delta_shares * beta
            beta_notional += bu.net_delta_notional * beta
        total = PortfolioTotal(
            net_delta_shares=beta_delta, net_delta_notional=beta_notional,
            gamma=gamma_sum, vega_per_vol_point=vega_sum, theta_per_day=theta_sum, rho_per_bp=rho_sum,
        )
        total_delta_is_meaningful = True
        warnings.append(
            f"total.net_delta_shares/notional is beta-weighted to {inp.reference_underlying!r}. "
            "gamma/vega/theta/rho totals are the raw sum of each underlying's dollar Greeks and "
            "ignore differing expiries and term structure - arithmetically valid, risk-wise a "
            "simplification."
        )
    else:
        gamma_sum = sum(bu.gamma for bu in by_underlying.values())
        vega_sum = sum(bu.vega_per_vol_point for bu in by_underlying.values())
        theta_sum = sum(bu.theta_per_day for bu in by_underlying.values())
        rho_sum = sum(bu.rho_per_bp for bu in by_underlying.values())
        total = PortfolioTotal(
            net_delta_shares=None, net_delta_notional=None,
            gamma=gamma_sum, vega_per_vol_point=vega_sum, theta_per_day=theta_sum, rho_per_bp=rho_sum,
        )
        total_delta_is_meaningful = False
        warnings.append(
            "positions span more than one underlying with no beta_map/reference_underlying - "
            "summing delta across different underlyings is meaningless, so total.net_delta_shares "
            "and total.net_delta_notional are null. gamma/vega/theta/rho totals are still reported "
            "but ignore each underlying's price scale and term structure."
        )

    first_leg = inp.positions[0]
    receipt = verify_mod.compute_receipt(
        inp.verify, S=first_leg.S, K=first_leg.K, T=first_leg.T, r=first_leg.r,
        sigma=first_leg.sigma, q=first_leg.q, kind=first_leg.kind, style=first_leg.style,
        steps=first_leg.steps,
    )

    return PortfolioGreeksOutput(
        by_underlying=by_underlying, total=total,
        total_delta_is_meaningful=total_delta_is_meaningful, warnings=warnings,
        verification=receipt, verification_scope="first leg only",
    )
