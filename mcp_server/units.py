"""Greek unit conversion + labelling.

`engine.bs.bs_greeks` / `engine.binomial.crr_greeks` return vega per 1.00 vol,
theta per YEAR, and rho per 1.00 rate. An LLM asked to relay these numbers
will, by default, assume the "conventional" trading-desk units instead
(vega per vol *point*, theta per *day*, rho per *basis point*) and misreport
by 100x / 365x / 10000x. Every tool that returns Greeks must return both the
raw engine units and the conventional ones, labelled, so the model never has
to guess.
"""
from __future__ import annotations

GREEK_UNITS = {
    "delta": "per 1 unit of underlying",
    "gamma": "per (1 unit of underlying)^2",
    "vega": "per 1.00 vol (i.e. per 100 vol points)",
    "theta": "per year",
    "rho": "per 1.00 rate (i.e. per 10,000 bp)",
}

CONVENTIONAL_UNITS = {
    "vega_per_vol_point": "per 0.01 vol (1 vol point)",
    "theta_per_day": "per calendar day",
    "rho_per_bp": "per 1 basis point (0.0001) of rate",
}


def vega_per_vol_point(vega: float) -> float:
    """Vega scaled from 'per 1.00 vol' to the conventional 'per 1 vol point'."""
    return vega * 0.01


def theta_per_day(theta: float) -> float:
    """Theta scaled from 'per year' to 'per calendar day' (365-day convention)."""
    return theta / 365.0


def rho_per_bp(rho: float) -> float:
    """Rho scaled from 'per 1.00 rate' to 'per 1 basis point'."""
    return rho * 1e-4


def gamma_dollar_per_1pct(gamma: float, S: float) -> float:
    """Dollar (notional) delta change for a 1% move in the underlying spot.

    gamma is per (1 unit of underlying)^2; scaling by S^2 * 0.01 converts a
    1.00-unit gamma into the dollar delta shift caused by a 1% spot move.
    """
    return gamma * S * S * 0.01


def conventional_greeks(greeks: dict) -> dict:
    """Build the {vega_per_vol_point, theta_per_day, rho_per_bp} block."""
    return {
        "vega_per_vol_point": vega_per_vol_point(greeks["vega"]),
        "theta_per_day": theta_per_day(greeks["theta"]),
        "rho_per_bp": rho_per_bp(greeks["rho"]),
    }
