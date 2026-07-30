"""The MCPServer instance and its five tool registrations.

Tool functions take flat, individually-typed keyword parameters (S, K, T, ...)
rather than a single wrapping pydantic model - `mcp` 2.0's MCPServer derives
each tool's JSON schema straight from the function signature, and a single
BaseModel parameter gets nested under one arbitrary key instead of exposing
its fields directly (verified against the installed mcp==2.0.0; see
schemas.py's module docstring). `base`/`shocks`/`position`/`positions` stay
as nested model parameters for scenario_analysis/portfolio_greeks because the
plan's own schema calls for nested objects there.

Engine routing (`method="auto"`): European -> closed-form (`bs`); American ->
CRR tree (`crr`). `bs` and `mc` explicitly reject `style="american"` -
engine.bs is a European closed-form and engine.montecarlo has no
Longstaff-Schwartz regression for early exercise (see engine/montecarlo.py's
own module docstring) - the server does not paper over that gap.
"""
from __future__ import annotations

import math

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from engine.bs import bs_greeks, bs_price
from engine.binomial import crr_greeks, crr_price
from engine.iv import IVNoRootError, IVRepriceError, implied_vol as engine_implied_vol
from engine.montecarlo import mc_price
from mcp_server import verify as verify_mod
from mcp_server.portfolio import build_portfolio_greeks
from mcp_server.scenario import build_scenario_analysis
from mcp_server.schemas import (
    ComputeGreeksOutput,
    CrossMethodSnapshot,
    GreeksMethod,
    ImpliedVolOutput,
    Kind,
    Method,
    NoArbBounds,
    PortfolioGreeksInput,
    PortfolioGreeksOutput,
    PortfolioLeg,
    PriceOptionOutput,
    ScenarioAnalysisInput,
    ScenarioAnalysisOutput,
    ScenarioBase,
    ScenarioPosition,
    ScenarioShocks,
    Style,
    UnderlyingPosition,
    VerifyTier,
    K_field,
    S_field,
    T_field,
    n_paths_field,
    price_field,
    q_field,
    r_field,
    sigma_field,
    steps_field,
)
from mcp_server.units import GREEK_UNITS, conventional_greeks

_READ_ONLY = ToolAnnotations(readOnlyHint=True)

server = MCPServer(
    "options-mcp",
    title="Options Pricing MCP",
    version="0.1.0",
    instructions=(
        "Options pricing/Greeks/IV/scenario/portfolio tools backed by three "
        "independent, cross-checked pricers (Black-Scholes closed form, a CRR "
        "binomial tree, and seeded Monte Carlo). Every response carries a "
        "`verification` receipt: machine-checked invariants (put-call parity, "
        "no-arbitrage bounds, and at verify='full', cross-method agreement) "
        "evaluated at your exact parameters - check `verification.all_passed` "
        "before trusting a number. method='auto' routes European style to the "
        "closed form and American style to the tree; 'bs' and 'mc' reject "
        "style='american' rather than silently mispricing early exercise."
    ),
)


def _resolve_price_method(method: str, style: str) -> str:
    if method == "auto":
        return "crr" if style == "american" else "bs"
    if method in ("bs", "mc") and style == "american":
        raise ValueError(
            f"method={method!r} does not support style='american': "
            "engine.bs is European closed-form and engine.montecarlo has no "
            "Longstaff-Schwartz early-exercise regression. Use method='crr' or method='auto'."
        )
    return method


@server.tool(
    name="price_option",
    title="Price an option",
    description=(
        "Price a European or American vanilla option with Black-Scholes, a CRR "
        "binomial tree, or Monte Carlo. Returns a verification receipt proving "
        "the price against your exact parameters (put-call parity, no-arbitrage "
        "bounds, and optionally cross-method agreement)."
    ),
    annotations=_READ_ONLY,
)
def price_option(
    S: float = S_field(), K: float = K_field(), T: float = T_field(),
    r: float = r_field(), sigma: float = sigma_field(), q: float = q_field(),
    kind: Kind = "call", style: Style = "european", method: Method = "auto",
    steps: int = steps_field(1000), n_paths: int = n_paths_field(100_000), seed: int = 0,
    verify: VerifyTier = "fast",
) -> PriceOptionOutput:
    method_used = _resolve_price_method(method, style)
    std_error = None

    if method_used == "bs":
        price = bs_price(S, K, T, r, sigma, q, kind)
    elif method_used == "crr":
        price = crr_price(S, K, T, r, sigma, q, kind, american=(style == "american"), steps=steps)
    else:  # mc
        price, std_error = mc_price(S, K, T, r, sigma, q, kind, n_paths=n_paths, seed=seed)

    receipt_steps = min(steps, 500)
    receipt_n_paths = min(n_paths, 20_000)

    cross_method = None
    if verify == "full":
        snap = verify_mod.cross_method_snapshot(
            S, K, T, r, sigma, q, kind, style, steps=receipt_steps, n_paths=receipt_n_paths, seed=seed,
        )
        cross_method = CrossMethodSnapshot(**snap)

    receipt = verify_mod.compute_receipt(
        verify, S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, style=style,
        price=price, std_error=std_error, method_used=method_used,
        steps=receipt_steps, n_paths=receipt_n_paths, seed=seed,
    )

    return PriceOptionOutput(
        price=price, method_used=method_used, std_error=std_error,
        cross_method=cross_method, verification=receipt,
    )


@server.tool(
    name="compute_greeks",
    title="Compute option Greeks",
    description=(
        "Delta/gamma/vega/theta/rho for a European (closed form) or American "
        "(finite-difference on a CRR tree) option. Returns BOTH the engine's "
        "raw units (vega per 1.00 vol, theta per year, rho per 1.00 rate) and "
        "conventional trading units (vega per vol point, theta per day, rho "
        "per bp) - the raw units are the ones an LLM tends to silently "
        "misreport by 100x/365x/10000x if only one form is given."
    ),
    annotations=_READ_ONLY,
)
def compute_greeks(
    S: float = S_field(), K: float = K_field(), T: float = T_field(),
    r: float = r_field(), sigma: float = sigma_field(), q: float = q_field(),
    kind: Kind = "call", style: Style = "european", method: GreeksMethod = "auto",
    steps: int = steps_field(500, description="CRR tree steps (American only)"), verify: VerifyTier = "fast",
) -> ComputeGreeksOutput:
    method_used = "crr" if (method == "auto" and style == "american") else (
        "bs" if method == "auto" else method
    )
    if method_used == "bs" and style == "american":
        raise ValueError(
            "method='bs' does not support style='american': closed-form Greeks assume no "
            "early exercise. Use method='crr' or method='auto'."
        )

    finite_difference = method_used == "crr"
    if finite_difference:
        greeks = crr_greeks(S, K, T, r, sigma, q, kind, american=(style == "american"), steps=steps)
    else:
        greeks = bs_greeks(S, K, T, r, sigma, q, kind)

    receipt = verify_mod.compute_receipt(
        verify, S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, style=style,
        method_used=method_used, steps=min(steps, 500),
    )

    units = dict(GREEK_UNITS)
    units.update({
        "vega_per_vol_point": "per 0.01 vol (1 vol point)",
        "theta_per_day": "per calendar day",
        "rho_per_bp": "per 1 basis point (0.0001) of rate",
    })

    return ComputeGreeksOutput(
        greeks=greeks, conventional=conventional_greeks(greeks), units=units,
        method_used=method_used, finite_difference=finite_difference, verification=receipt,
    )


@server.tool(
    name="implied_vol",
    title="Invert a quote to implied volatility",
    description=(
        "Solve for Black-Scholes implied volatility given an observed price. "
        "Always returns no-arbitrage bounds as data (not a stringified "
        "exception) so a failure can be reasoned about: status='outside_no_"
        "arb_bounds' means the quote itself is inconsistent with the model, "
        "before any root-finding is attempted."
    ),
    annotations=_READ_ONLY,
)
def implied_vol(
    price: float = price_field(), S: float = S_field(), K: float = K_field(),
    T: float = T_field(), r: float = r_field(), q: float = q_field(),
    kind: Kind = "call", verify: VerifyTier = "fast",
) -> ImpliedVolOutput:
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if kind == "call":
        lower = max(S * df_q - K * df_r, 0.0)
        upper = S * df_q
    else:
        lower = max(K * df_r - S * df_q, 0.0)
        upper = K * df_r
    bounds = NoArbBounds(lower=lower, upper=upper)

    if not (lower < price < upper):
        receipt = verify_mod.iv_receipt(verify, S=S, price=price, lower=lower, upper=upper)
        return ImpliedVolOutput(
            implied_vol=None, status="outside_no_arb_bounds", bounds=bounds,
            reprice_error=None, verification=receipt,
        )

    try:
        sigma = engine_implied_vol(price, S, K, T, r, q, kind)
    except IVRepriceError as exc:
        receipt = verify_mod.iv_receipt(verify, S=S, price=price, lower=lower, upper=upper)
        return ImpliedVolOutput(
            implied_vol=None, status="reprice_check_failed", bounds=bounds,
            reprice_error=exc.residual, verification=receipt,
        )
    except IVNoRootError:
        receipt = verify_mod.iv_receipt(verify, S=S, price=price, lower=lower, upper=upper)
        return ImpliedVolOutput(
            implied_vol=None, status="no_root", bounds=bounds,
            reprice_error=None, verification=receipt,
        )

    reprice_error = abs(bs_price(S, K, T, r, sigma, q, kind) - price)
    receipt = verify_mod.iv_receipt(verify, S=S, price=price, lower=lower, upper=upper,
                                     reprice_error=reprice_error)
    return ImpliedVolOutput(
        implied_vol=sigma, status="ok", bounds=bounds,
        reprice_error=reprice_error, verification=receipt,
    )


@server.tool(
    name="scenario_analysis",
    title="Shock-grid scenario / stress analysis",
    description=(
        "Reprice a single option across a Cartesian grid of spot/vol/rate/time "
        "shocks and report P&L per point plus the worst and best outcomes. "
        "days_forward shifts time to expiry and CLAMPS at a near-zero floor "
        "instead of raising - each affected grid point is flagged via "
        "expiry_clamped. The `verification` receipt only checks the BASE "
        "point's parameters, not every grid point - see `verification_scope`."
    ),
    annotations=_READ_ONLY,
)
def scenario_analysis(
    base: ScenarioBase, shocks: ScenarioShocks, position: ScenarioPosition | None = None,
    method: Method = "auto", verify: VerifyTier = "fast", max_points: int = 400,
    steps: int = 200, n_paths: int = 20_000,
) -> ScenarioAnalysisOutput:
    inp = ScenarioAnalysisInput(
        base=base, shocks=shocks, position=position or ScenarioPosition(),
        method=method, verify=verify, max_points=max_points, steps=steps, n_paths=n_paths,
    )
    return build_scenario_analysis(inp)


@server.tool(
    name="portfolio_greeks",
    title="Aggregate portfolio Greeks",
    description=(
        "Aggregate Greeks across multi-leg option (and optional stock) "
        "positions, grouped by underlying - Greeks are only additive within a "
        "single underlying. A cross-underlying `total` is only produced when "
        "there is exactly one underlying, or a beta_map + reference_underlying "
        "is supplied to beta-weight delta; otherwise total_delta_is_meaningful "
        "is false and total.net_delta_* is null. The `verification` receipt "
        "only checks the FIRST leg's parameters, not every leg in the "
        "portfolio - see `verification_scope`."
    ),
    annotations=_READ_ONLY,
)
def portfolio_greeks(
    positions: list[PortfolioLeg],
    underlying_positions: list[UnderlyingPosition] | None = None,
    beta_map: dict[str, float] | None = None,
    reference_underlying: str | None = None,
    verify: VerifyTier = "fast",
) -> PortfolioGreeksOutput:
    inp = PortfolioGreeksInput(
        positions=positions, underlying_positions=underlying_positions,
        beta_map=beta_map, reference_underlying=reference_underlying, verify=verify,
    )
    return build_portfolio_greeks(inp)
