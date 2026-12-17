"""Long-only constrained frontier and forecast-uncertainty-aware allocation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize, minimize_scalar

from .risk_model import risk_contribution


@dataclass(frozen=True)
class Mandate:
    """Ordered allocation bounds, group exposures and the feasible reference."""

    assets: list[str]
    lower: np.ndarray
    upper: np.ndarray
    groups: np.ndarray
    group_lower: np.ndarray
    group_upper: np.ndarray
    group_names: list[str]
    reference: np.ndarray

    @classmethod
    def from_config(cls, settings: dict) -> "Mandate":
        assets = list(settings["assets"])
        lower, upper = np.asarray(list(settings["assets"].values())).T
        names = list(settings["groups"])
        group_lower, group_upper = np.asarray([settings["groups"][n]["limits"] for n in names]).T
        groups = np.asarray([[key in settings["groups"][n]["assets"] for key in assets]
                             for n in names], dtype=float)
        result = cls(assets, lower, upper, groups, group_lower, group_upper,
                     names, np.asarray(settings["reference"]))
        result.validate(result.reference)
        return result

    def checks(self, weights: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame({
            "allocation": ["Total", *self.assets, *self.group_names],
            "minimum": np.r_[1, self.lower, self.group_lower],
            "maximum": np.r_[1, self.upper, self.group_upper],
            "weight": np.r_[weights.sum(), weights, self.groups @ weights],
        }).set_index("allocation")
        frame["compliant"] = frame.weight.between(frame.minimum - 1e-7, frame.maximum + 1e-7)
        frame["binding"] = np.select([
            np.isclose(frame.weight, frame.minimum, atol=1e-7, rtol=0),
            np.isclose(frame.weight, frame.maximum, atol=1e-7, rtol=0),
        ], ["minimum", "maximum"], default="")
        frame.loc["Total", "binding"] = "equality"
        return frame

    def validate(self, weights: np.ndarray) -> None:
        if (len(weights) != len(self.assets) or not np.isfinite(weights).all()
                or not self.checks(weights).compliant.all() or min(weights) < -1e-7):
            raise ValueError(f"Allocation violates the mandate: {weights}")


def maximize_return(mu: np.ndarray, mandate: Mandate) -> np.ndarray:
    """Use a linear program for the right endpoint of the efficient frontier."""
    result = linprog(-mu, A_ub=np.vstack((mandate.groups, -mandate.groups)),
                     b_ub=np.r_[mandate.group_upper, -mandate.group_lower],
                     A_eq=np.ones((1, len(mu))), b_eq=[1.0],
                     bounds=list(zip(mandate.lower, mandate.upper)), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    mandate.validate(result.x)
    return result.x


def solve(mu: np.ndarray, sigma: np.ndarray, mandate: Mandate, *,
          objective: str, rf: float = 0, uncertainty: np.ndarray | None = None,
          risk_aversion: float = 4, uncertainty_aversion: float = 1,
          target: float | None = None, start: np.ndarray | None = None) -> np.ndarray:
    """Solve a convex quadratic or robust problem, or a Sharpe ratio problem."""
    excess = mu - rf
    constraints = [
        LinearConstraint(np.ones((1, len(mu))), 1, 1),
        LinearConstraint(mandate.groups, mandate.group_lower, mandate.group_upper),
    ]
    if target is not None:
        constraints.append(LinearConstraint(mu[None, :], target, np.inf))

    def value(weights):
        marginal = sigma @ weights
        variance = weights @ marginal
        if objective == "variance":
            return variance, 2 * marginal
        if objective == "sharpe":
            vol = np.sqrt(variance)
            premium = weights @ excess
            return -premium / vol, -excess / vol + premium * marginal / vol**3
        if objective != "robust" or uncertainty is None:
            raise ValueError(f"Unsupported objective or missing uncertainty: {objective}")
        penalty = np.linalg.norm(weights * uncertainty)
        error_gradient = weights * uncertainty**2 / penalty if penalty > 0 else np.zeros_like(weights)
        utility = weights @ mu - .5 * risk_aversion * variance - uncertainty_aversion * penalty
        return -utility, -mu + risk_aversion * marginal + uncertainty_aversion * error_gradient

    result = minimize(value, mandate.reference if start is None else start, jac=True, method="SLSQP",
                      bounds=Bounds(mandate.lower, mandate.upper), constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success or (target is not None and result.x @ mu < target - 1e-7):
        raise RuntimeError(f"{objective} optimization failed: {result.message}")
    mandate.validate(result.x)
    return result.x


def optimize(mu: np.ndarray, sigma: np.ndarray, uncertainty: np.ndarray, rf: float,
             mandate: Mandate, settings: dict, preliminary: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return feasible model portfolios and the upper mean-variance frontier."""
    minimum = solve(mu, sigma, mandate, objective="variance")
    maximum = maximize_return(mu, mandate)
    optimized = [
        solve(mu, sigma, mandate, objective="sharpe", rf=rf, start=start)
        for start in [minimum, maximum, mandate.reference]
    ]
    sharpe = max(optimized, key=lambda w: (w @ mu - rf) / np.sqrt(w @ sigma @ w))
    robust = solve(mu, sigma, mandate, objective="robust", uncertainty=uncertainty,
                   risk_aversion=settings["risk_aversion"], uncertainty_aversion=settings["uncertainty_aversion"])
    blend = settings["reference_blend"]
    if not 0 <= blend <= 1:
        raise ValueError("Reference blend must lie in [0, 1]")
    if preliminary is None:
        preliminary = (1 - blend) * robust + blend * mandate.reference
    point, grid = efficient_points(mu, sigma, uncertainty, mandate, settings, minimum, maximum)
    final = best_efficient(point, grid, mu, sigma, uncertainty, settings)
    upper_maximum = point(grid[-1])
    matched = point(np.clip(preliminary @ mu, *grid[[0, -1]]))
    weights = pd.DataFrame([mandate.reference, minimum, upper_maximum, sharpe, robust, preliminary, matched, final],
                           index=["Reference", "Minimum variance", "Maximum return", "Maximum Sharpe",
                                  "Robust", "Preliminary", "Matched preliminary return", "Final"],
                           columns=mandate.assets)
    for _, row in weights.iterrows():
        mandate.validate(row.to_numpy())
    frontier = []
    for level in sorted(set(grid) | {final @ mu, matched @ mu}):
        w = point(np.clip(level, *grid[[0, -1]]))
        frontier.append([w @ mu, np.sqrt(w @ sigma @ w), robust_score(w, mu, sigma, uncertainty, settings), *w])
    return weights, pd.DataFrame(frontier, columns=["expected_return", "volatility", "robust_score", *mandate.assets])


def robust_score(w, mu, sigma, uncertainty, settings):
    """Evaluate the same utility used for the robust portfolio."""
    return (w @ mu - .5 * settings["risk_aversion"] * (w @ sigma @ w)
            - settings["uncertainty_aversion"] * np.linalg.norm(w * uncertainty))


def efficient_points(mu, sigma, uncertainty, mandate, settings, minimum=None, maximum=None):
    """Return a minimum-variance solver parametrized by target return."""
    if minimum is None:
        minimum = solve(mu, sigma, mandate, objective="variance")
    if maximum is None:
        maximum = maximize_return(mu, mandate)
    lower, upper = minimum @ mu, maximum @ mu
    grid = np.linspace(lower, upper, settings["frontier_points"])
    cache = {lower: minimum}

    def point(target):
        if target not in cache:
            mix = (target - lower) / (upper - lower)
            start = (1 - mix) * minimum + mix * maximum
            try:
                cache[target] = solve(mu, sigma, mandate, objective="variance", target=target, start=start)
            except RuntimeError:
                # The LP endpoint is feasible but has no strict target-return slack.
                # Retry from the same feasible blend with negligible numerical slack.
                cache[target] = solve(mu, sigma, mandate, objective="variance", target=target - 1e-9, start=start)
        return cache[target]

    return point, grid


def best_efficient(point, grid, mu, sigma, uncertainty, settings, refine=True):
    """Search the sampled frontier and refine around each interior score maximum."""
    def objective(target):
        return -robust_score(point(target), mu, sigma, uncertainty, settings)

    scores = np.array([objective(target) for target in grid])
    candidates = [(scores.min(), grid[scores.argmin()])]
    if refine:
        for i in np.flatnonzero((scores[1:-1] <= scores[:-2]) & (scores[1:-1] <= scores[2:])) + 1:
            if grid[i+1] - grid[i-1] > 1e-8:
                result = minimize_scalar(objective, bounds=(grid[i-1], grid[i+1]), method="bounded",
                                         options={"xatol": 1e-9})
                if result.success:
                    candidates.append((result.fun, result.x))
    return point(min(candidates)[1])


def verify_efficiency(weights, mu, sigma, mandate):
    """Check equal-return and higher-return dominance at stated solver tolerances."""
    target, variance = weights @ mu, weights @ sigma @ weights
    equal = solve(mu, sigma, mandate, objective="variance", target=target, start=weights)
    variance_gap = variance - equal @ sigma @ equal
    return_step = 1e-5
    maximum = maximize_return(mu, mandate)
    higher_gap = None
    if maximum @ mu >= target + return_step:
        mix = return_step / (maximum @ mu - target)
        better = solve(mu, sigma, mandate, objective="variance", target=target + return_step,
                       start=(1 - mix) * weights + mix * maximum)
        higher_gap = better @ sigma @ better - variance
    if abs(variance_gap) > 2e-8 or (higher_gap is not None and higher_gap <= 1e-10):
        raise ValueError(f"Final allocation failed frontier verification: {variance_gap}, {higher_gap}")
    return {"equal_return_variance_gap": float(variance_gap), "higher_return_step": return_step,
            "higher_return_variance_increase": None if higher_gap is None else float(higher_gap)}


def contributions(weights: pd.Series, mu: np.ndarray, sigma: np.ndarray,
                  mandate: Mandate, asset_vol: pd.Series) -> pd.DataFrame:
    """Connect final position weights to constraints and contributions."""
    checks = mandate.checks(weights.to_numpy()).loc[mandate.assets].copy()
    checks["active_weight"] = weights - mandate.reference
    checks["expected_return"] = mu
    checks["historical_volatility"] = asset_vol
    checks["return_contribution"] = weights * mu
    checks["volatility_contribution"] = risk_contribution(weights.to_numpy(), sigma)
    return checks
