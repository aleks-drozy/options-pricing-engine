"""Per-call verification receipts - the differentiator.

Every pricing/greeks/IV/scenario/portfolio tool attaches a `Receipt`: a set of
machine-checked invariants evaluated at the CALLER'S EXACT parameters, not a
CI badge computed once and forgotten. The agent that receives a number is
also told how much to trust it.

Checks reuse the same closed-form/tree/MC building blocks as validation/,
imported here as module-level names (not `from x import y` inside functions)
specifically so a test can `monkeypatch.setattr(verify, "bs_price", broken)`
and prove the receipt actually notices a broken pricer.
"""
from __future__ import annotations

import math
import time
from typing import Literal

from pydantic import BaseModel

from engine.bs import bs_price
from engine.binomial import crr_price
from engine.montecarlo import mc_price

Tier = Literal["off", "fast", "full"]


class Check(BaseModel):
    name: str
    passed: bool
    residual: float
    tolerance: float
    detail: str


class Receipt(BaseModel):
    tier: Tier
    # None when checks is empty (e.g. verify="off") - vacuous-truth all() over
    # zero checks would otherwise silently report True for "nothing was
    # checked". bool once at least one check has actually run.
    all_passed: bool | None
    checks: list[Check]
    elapsed_ms: float


def _no_arb_bounds(S: float, K: float, T: float, r: float, q: float, kind: str,
                    style: str = "european") -> tuple[float, float]:
    """Same bound formula engine.iv.implied_vol derives inline, factored out
    here so it can be evaluated independently of running the IV solver.

    European bounds are discounted (no early exercise). American bounds
    differ: the upper bound is undiscounted (the holder can exercise now,
    so the option can never be worth more than the underlying/strike
    itself), and the lower bound is the max of intrinsic value (immediate
    exercise) and the European lower bound (American >= European always
    holds) - both are independently valid lower bounds, and either can
    dominate depending on q. Default "european" keeps the docstring's
    contract with engine.iv.implied_vol intact.
    """
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if style == "american":
        if kind == "call":
            return max(S - K, S * df_q - K * df_r, 0.0), S
        return max(K - S, K * df_r - S * df_q, 0.0), K
    if kind == "call":
        lower = max(S * df_q - K * df_r, 0.0)
        upper = S * df_q
    else:
        lower = max(K * df_r - S * df_q, 0.0)
        upper = K * df_r
    return lower, upper


def cross_method_snapshot(S: float, K: float, T: float, r: float, sigma: float, q: float,
                           kind: str, style: str, steps: int = 500,
                           n_paths: int = 20_000, seed: int = 0) -> dict:
    """bs vs crr vs mc (European) or crr(N) vs crr(2N) (American), same params."""
    if style == "american":
        crr_n = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind,
                           american=True, steps=steps)
        crr_2n = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind,
                            american=True, steps=steps * 2)
        return {"bs": None, "crr": crr_n, "crr_fine": crr_2n, "mc": None, "mc_se": None,
                "max_spread": abs(crr_n - crr_2n)}

    bs = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind)
    crr = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, american=False, steps=steps)
    mc, mc_se = mc_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, n_paths=n_paths, seed=seed)
    spread = max(abs(bs - crr), abs(bs - mc), abs(crr - mc))
    return {"bs": bs, "crr": crr, "mc": mc, "mc_se": mc_se, "max_spread": spread}


def _check_put_call_parity(S: float, K: float, T: float, r: float, sigma: float, q: float) -> Check:
    c = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind="call")
    p = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind="put")
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    residual = abs(c - p - rhs)
    tolerance = 1e-10
    return Check(
        name="put_call_parity", passed=residual < tolerance,
        residual=residual, tolerance=tolerance,
        detail=f"C-P={c - p:.10f} vs S*e^-qT-K*e^-rT={rhs:.10f}",
    )


def _check_no_arb_bounds(S: float, K: float, T: float, r: float, sigma: float, q: float,
                          kind: str, style: str, price: float | None, steps: int) -> Check:
    lower, upper = _no_arb_bounds(S, K, T, r, q, kind, style)
    if price is not None:
        price_checked = price
    elif style == "american":
        price_checked = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind,
                                   american=True, steps=steps)
    else:
        price_checked = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind)
    residual = max(lower - price_checked, price_checked - upper, 0.0)
    tolerance = 1e-9
    return Check(
        name="no_arb_bounds", passed=residual <= tolerance,
        residual=residual, tolerance=tolerance,
        detail=f"price={price_checked:.6f} bounds=({lower:.6f}, {upper:.6f})",
    )


def _check_cross_method_agreement(S: float, K: float, T: float, r: float, sigma: float, q: float,
                                   kind: str, style: str, steps: int, n_paths: int, seed: int) -> Check:
    snap = cross_method_snapshot(S, K, T, r, sigma, q, kind, style, steps, n_paths, seed)
    if style == "american":
        tolerance = max(0.05, 0.01 * abs(snap["crr"]))
        passed = snap["max_spread"] <= tolerance
        detail = f"crr(N={steps})={snap['crr']:.6f} crr(N={steps * 2})={snap['crr_fine']:.6f}"
    else:
        tolerance = max(0.05, 0.01 * abs(snap["bs"]))
        mc_within_se = abs(snap["mc"] - snap["bs"]) <= 3 * snap["mc_se"] + 1e-9
        passed = (snap["max_spread"] <= tolerance) and mc_within_se
        detail = f"bs={snap['bs']:.6f} crr={snap['crr']:.6f} mc={snap['mc']:.6f}±{snap['mc_se']:.6f}"
    return Check(name="cross_method_agreement", passed=passed,
                 residual=snap["max_spread"], tolerance=tolerance, detail=detail)


def _check_american_ge_european(S: float, K: float, T: float, r: float, sigma: float, q: float,
                                 kind: str, steps: int) -> Check:
    eu = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, american=False, steps=steps)
    am = crr_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind, american=True, steps=steps)
    residual = max(eu - am, 0.0)
    tolerance = 1e-9
    return Check(
        name="american_ge_european", passed=am >= eu - tolerance,
        residual=residual, tolerance=tolerance,
        detail=f"european={eu:.6f} american={am:.6f}",
    )


def _check_mc_standard_error(price: float, std_error: float) -> Check:
    rel_se = std_error / abs(price) if price else float("inf")
    tolerance = 0.05
    return Check(
        name="mc_standard_error", passed=rel_se < tolerance,
        residual=rel_se, tolerance=tolerance,
        detail=f"se={std_error:.6g} price={price:.6g} relative_se={rel_se:.4%}",
    )


def compute_receipt(tier: Tier, *, S: float, K: float, T: float, r: float, sigma: float, q: float,
                     kind: str, style: str = "european", price: float | None = None,
                     std_error: float | None = None, method_used: str | None = None,
                     steps: int = 500, n_paths: int = 20_000, seed: int = 0) -> Receipt:
    if tier not in ("off", "fast", "full"):
        raise ValueError(f"tier must be one of off/fast/full (got {tier!r})")
    t0 = time.perf_counter()
    checks: list[Check] = []
    if tier != "off":
        checks.append(_check_put_call_parity(S, K, T, r, sigma, q))
        checks.append(_check_no_arb_bounds(S, K, T, r, sigma, q, kind, style, price, steps))
        if style == "american":
            checks.append(_check_american_ge_european(S, K, T, r, sigma, q, kind, steps))
        if method_used == "mc" and std_error is not None and price is not None:
            checks.append(_check_mc_standard_error(price, std_error))
        if tier == "full":
            checks.append(_check_cross_method_agreement(S, K, T, r, sigma, q, kind, style,
                                                          steps, n_paths, seed))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    all_passed = all(c.passed for c in checks) if checks else None
    return Receipt(tier=tier, all_passed=all_passed, checks=checks, elapsed_ms=elapsed_ms)


def iv_receipt(tier: Tier, *, S: float, price: float, lower: float, upper: float,
               reprice_error: float | None = None) -> Receipt:
    """Receipt for implied_vol: no_arb_bounds is the check that was already
    computed to decide status; reprice_accuracy mirrors the tolerance
    engine.iv.implied_vol itself enforces (1e-6 * S) before returning a root.

    implied_vol has no full-tier-only check (no cross_method_agreement here),
    so a requested tier="full" executes exactly the same checks as "fast" -
    the reported `tier` reflects what actually ran, not what was requested,
    so the two can never silently diverge.
    """
    executed_tier: Tier = "off" if tier == "off" else "fast"
    t0 = time.perf_counter()
    checks: list[Check] = []
    if executed_tier != "off":
        residual = max(lower - price, price - upper, 0.0)
        tolerance = 1e-9
        checks.append(Check(
            name="no_arb_bounds", passed=residual <= tolerance,
            residual=residual, tolerance=tolerance,
            detail=f"price={price:.6f} bounds=({lower:.6f}, {upper:.6f})",
        ))
        if reprice_error is not None:
            tol = 1e-6 * S
            checks.append(Check(
                name="reprice_accuracy", passed=reprice_error < tol,
                residual=reprice_error, tolerance=tol,
                detail=f"|bs_price(implied_vol) - quoted price|={reprice_error:.3e}",
            ))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    all_passed = all(c.passed for c in checks) if checks else None
    return Receipt(tier=executed_tier, all_passed=all_passed, checks=checks, elapsed_ms=elapsed_ms)
