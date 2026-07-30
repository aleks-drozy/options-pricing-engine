"""Pydantic models for the five MCP tools.

Field constraints mirror engine.bs.validate_inputs (S>0, K>0, T>0, sigma>0)
plus r>=0, q>=0 (the engine itself allows negative rates, but every tool in
this server rejects them at the schema boundary - a negative-rate scenario
run should go through scenario_analysis's rate_bp shocks, not the base
inputs, so a typo doesn't silently price a nonsense contract).

Design note on parameter shape: MCP tool functions are registered with
individual flat keyword parameters (S, K, T, ... in server.py), NOT a single
wrapping BaseModel - the `mcp` 2.0 SDK derives the tool's JSON schema from the
function signature, and wrapping every argument inside one model produces a
schema where the whole call has to be nested under a single arbitrary key
(verified directly against mcp==2.0.0's MCPServer.tool()). The *Input models
below exist for (a) fast, server-free unit tests of the validation boundary
in test_mcp_schemas.py, and (b) internal reuse by scenario.py/portfolio.py,
which is why price_option/compute_greeks/implied_vol - whose MCP-facing
parameters are flat scalars - still get a convenience model, constructed
from the same Field(...) constraints server.py's flat parameters use.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from mcp_server.verify import Receipt

Kind = Literal["call", "put"]
Style = Literal["european", "american"]
Method = Literal["auto", "bs", "crr", "mc"]
GreeksMethod = Literal["auto", "bs", "crr"]
VerifyTier = Literal["off", "fast", "full"]


def S_field() -> float:
    return Field(gt=0, description="Spot price of the underlying")


def K_field() -> float:
    return Field(gt=0, description="Strike price")


def T_field() -> float:
    return Field(gt=0, description="Time to expiry in years")


def r_field() -> float:
    return Field(ge=0, description="Continuously compounded risk-free rate")


def sigma_field() -> float:
    return Field(gt=0, description="Volatility, per sqrt(year)")


def q_field() -> float:
    return Field(default=0.0, ge=0, description="Continuously compounded dividend yield")


def price_field() -> float:
    return Field(gt=0, description="Observed option price / quote")


def steps_field(default: int, description: str = "CRR tree steps") -> int:
    return Field(default=default, ge=1, le=20_000, description=description)


def n_paths_field(default: int, description: str = "Monte Carlo paths") -> int:
    return Field(default=default, ge=2, le=5_000_000, description=description)


class _BaseOptionInputs(BaseModel):
    S: float = S_field()
    K: float = K_field()
    T: float = T_field()
    r: float = r_field()
    sigma: float = sigma_field()
    q: float = q_field()
    kind: Kind = "call"
    style: Style = "european"


# ---------------------------------------------------------------- price_option
class PriceOptionInput(_BaseOptionInputs):
    method: Method = "auto"
    steps: int = steps_field(1000)
    n_paths: int = n_paths_field(100_000)
    seed: int = 0
    verify: VerifyTier = "fast"


class CrossMethodSnapshot(BaseModel):
    bs: float | None = None
    crr: float | None = None
    mc: float | None = None
    mc_se: float | None = None
    max_spread: float


class PriceOptionOutput(BaseModel):
    price: float
    method_used: Literal["bs", "crr", "mc"]
    std_error: float | None = None
    cross_method: CrossMethodSnapshot | None = None
    verification: Receipt
    units: dict[str, str] = Field(
        default_factory=lambda: {"price": "currency per 1 unit of underlying"}
    )


# -------------------------------------------------------------- compute_greeks
class ComputeGreeksInput(_BaseOptionInputs):
    method: GreeksMethod = "auto"
    steps: int = steps_field(500, description="CRR tree steps (American only)")
    verify: VerifyTier = "fast"


class ComputeGreeksOutput(BaseModel):
    greeks: dict[str, float]
    conventional: dict[str, float]
    units: dict[str, str]
    method_used: Literal["bs", "crr"]
    finite_difference: bool
    verification: Receipt


# --------------------------------------------------------------- implied_vol
class ImpliedVolInput(BaseModel):
    price: float = price_field()
    S: float = S_field()
    K: float = K_field()
    T: float = T_field()
    r: float = r_field()
    q: float = q_field()
    kind: Kind = "call"
    verify: VerifyTier = "fast"


IVStatus = Literal["ok", "outside_no_arb_bounds", "no_root", "reprice_check_failed"]


class NoArbBounds(BaseModel):
    lower: float
    upper: float


class ImpliedVolOutput(BaseModel):
    implied_vol: float | None
    status: IVStatus
    bounds: NoArbBounds
    reprice_error: float | None
    verification: Receipt


# ----------------------------------------------------------- scenario_analysis
class ScenarioBase(BaseModel):
    S: float = S_field()
    K: float = K_field()
    T: float = T_field()
    r: float = r_field()
    sigma: float = sigma_field()
    q: float = q_field()
    kind: Kind = "call"
    style: Style = "european"


class ScenarioShocks(BaseModel):
    spot_pct: list[float] | None = Field(default=None, description="Percent spot moves, e.g. -10 for -10%")
    vol_abs: list[float] | None = Field(default=None, description="Absolute vol shift, e.g. 0.05 for +5 vol pts")
    rate_bp: list[float] | None = Field(default=None, description="Rate shift in basis points")
    days_forward: list[int] | None = Field(default=None, description="Calendar days to move time forward")

    @model_validator(mode="after")
    def _at_least_one_axis(self):
        if not any([self.spot_pct, self.vol_abs, self.rate_bp, self.days_forward]):
            raise ValueError("shocks must supply at least one of spot_pct/vol_abs/rate_bp/days_forward")
        return self


class ScenarioPosition(BaseModel):
    quantity: float = 1.0
    multiplier: float = 100.0
    entry_price: float | None = None


class ScenarioAnalysisInput(BaseModel):
    base: ScenarioBase
    shocks: ScenarioShocks
    position: ScenarioPosition = Field(default_factory=ScenarioPosition)
    method: Method = "auto"
    verify: VerifyTier = "fast"
    max_points: int = Field(default=400, ge=1, le=20_000)
    steps: int = Field(default=200, ge=1, le=20_000, description="CRR tree steps used per grid point")
    n_paths: int = Field(default=20_000, ge=2, le=5_000_000, description="MC paths used per grid point")


class ScenarioGridPoint(BaseModel):
    spot_pct: float = 0.0
    vol_abs: float = 0.0
    rate_bp: float = 0.0
    days_forward: int = 0
    S: float
    sigma: float
    r: float
    T: float
    expiry_clamped: bool = False
    price: float
    pnl: float
    pnl_pct: float | None


class ScenarioBasePoint(BaseModel):
    price: float
    greeks: dict[str, float]


class ScenarioAnalysisOutput(BaseModel):
    base: ScenarioBasePoint
    grid: list[ScenarioGridPoint]
    worst: ScenarioGridPoint | None
    best: ScenarioGridPoint | None
    dimensions_varied: list[str]
    truncated: bool
    verification: Receipt
    verification_scope: str = Field(
        description="What `verification` actually checked - the base point only, "
        "not every grid point in the shock repricing."
    )


# ----------------------------------------------------------- portfolio_greeks
class PortfolioLeg(BaseModel):
    underlying: str
    S: float = S_field()
    K: float = K_field()
    T: float = T_field()
    r: float = r_field()
    sigma: float = sigma_field()
    q: float = q_field()
    kind: Kind = "call"
    style: Style = "european"
    quantity: float = Field(description="Signed contract count; negative = short")
    multiplier: float = 100.0
    label: str | None = None
    steps: int = Field(default=300, ge=1, le=20_000, description="CRR tree steps (American legs only)")


class UnderlyingPosition(BaseModel):
    underlying: str
    shares: float
    S: float = S_field()


class PortfolioGreeksInput(BaseModel):
    positions: list[PortfolioLeg] = Field(min_length=1)
    underlying_positions: list[UnderlyingPosition] | None = None
    beta_map: dict[str, float] | None = None
    reference_underlying: str | None = None
    verify: VerifyTier = "fast"


class LegContribution(BaseModel):
    label: str
    delta_shares: float
    gamma: float
    vega: float
    theta: float
    rho: float


class UnderlyingGreeks(BaseModel):
    net_delta_shares: float
    net_delta_notional: float
    gamma: float
    gamma_dollar_per_1pct: float
    vega_per_vol_point: float
    theta_per_day: float
    rho_per_bp: float
    net_premium: float
    legs: list[LegContribution]


class PortfolioTotal(BaseModel):
    net_delta_shares: float | None
    net_delta_notional: float | None
    gamma: float
    vega_per_vol_point: float
    theta_per_day: float
    rho_per_bp: float


class PortfolioGreeksOutput(BaseModel):
    by_underlying: dict[str, UnderlyingGreeks]
    total: PortfolioTotal | None
    total_delta_is_meaningful: bool
    warnings: list[str]
    verification: Receipt
    verification_scope: str = Field(
        description="What `verification` actually checked - the first leg's "
        "parameters only, not every leg in the portfolio."
    )
