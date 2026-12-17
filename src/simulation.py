"""Joint asset-path simulations with conditional outlook and historical dependence."""

import numpy as np
import pandas as pd


MODELS = ("Gaussian", "Student-t", "Recentered block bootstrap", "Gaussian with forecast uncertainty")
PORTFOLIOS = ["Reference", "Preliminary", "Final", "Maximum Sharpe", "Minimum variance"]


def simulate(weekly, mu, sigma, uncertainty, weights, settings):
    """Draw joint 52-week paths and report both terminal loss and drawdown risk."""
    rng = np.random.default_rng(settings["seed"])
    paths, weeks, width = settings["paths"], 52, len(mu)
    if not np.isfinite(weekly).all().all() or (weekly <= -1).any().any():
        raise ValueError("Invalid history for simulation")
    block, df = settings["simulation_block_weeks"], settings["student_t_df"]
    if weeks % block or block > len(weekly) or df <= 2 or paths < 1:
        raise ValueError("Invalid simulation design")
    historical = np.log1p(weekly.to_numpy())
    windows = np.lib.stride_tricks.sliding_window_view(historical, block, axis=0).transpose(0, 2, 1)
    block_mean_gross = np.exp(windows.sum(axis=1)).mean(axis=0)
    block_drift = (np.log1p(mu) - weeks / block * np.log(block_mean_gross)) / weeks
    drift = np.expm1(np.log1p(mu) / weeks)
    factor = np.linalg.cholesky(sigma / weeks)
    chosen = weights.loc[PORTFOLIOS].to_numpy().T
    statistics, density, fan, bootstrap_comparison = [], [], [], []

    for model in MODELS:
        all_wealth, all_drawdown = [], []
        breaches = 0
        for offset in range(0, paths, 2000):
            batch = min(2000, paths - offset)
            if model == "Recentered block bootstrap":
                starts = rng.integers(len(windows), size=(batch, weeks // block))
                log_returns = windows[starts].reshape(batch, weeks, width)
                raw_wealth = np.prod(1 + np.expm1(log_returns) @ chosen, axis=1)
                bootstrap_comparison.append(raw_wealth)
                simulated = np.expm1(log_returns + block_drift)
            else:
                innovations = rng.standard_normal((batch, weeks, width)) @ factor.T
                if model == "Student-t":
                    innovations *= np.sqrt((df - 2) / rng.chisquare(df, (batch, weeks, 1)))
                if model == "Gaussian with forecast uncertainty":
                    centering = np.maximum(mu + rng.standard_normal((batch, 1, width)) * uncertainty, -.95)
                    simulated = np.expm1(np.log1p(centering) / weeks) + innovations
                else:
                    simulated = drift + innovations
                breaches += int(np.count_nonzero(simulated <= -1))
                simulated = np.maximum(simulated, -1)
            wealth = np.cumprod(1 + simulated @ chosen, axis=1)
            drawdown = wealth / np.maximum.accumulate(np.maximum(wealth, 1), axis=1) - 1
            all_wealth.append(wealth)
            all_drawdown.append(drawdown.min(axis=1))
        wealth = np.concatenate(all_wealth)
        depth = np.concatenate(all_drawdown)
        outcomes = wealth[:, -1] - 1
        for number, name in enumerate(PORTFOLIOS):
            terminal = outcomes[:, number]
            row = {"model": model, "portfolio": name, "paths": paths,
                   "mean_return": terminal.mean(), "loss_probability": (terminal < 0).mean(),
                   "median_drawdown": np.median(depth[:, number]),
                   "drawdown_p05": np.quantile(depth[:, number], .05), "asset_return_floor_hits": breaches}
            for threshold in (.05, .10, .20):
                row[f"loss_over_{int(threshold*100)}"] = (terminal < -threshold).mean()
            for confidence in (.95, .99):
                loss = -np.quantile(terminal, 1 - confidence)
                suffix = int(confidence * 100)
                row[f"var_{suffix}"] = loss
                row[f"es_{suffix}"] = -terminal[terminal <= -loss].mean()
            for q in (.01, .05, .50, .95, .99):
                row[f"terminal_eur_p{int(q*100):02}"] = 100000 * (1 + np.quantile(terminal, q))
            statistics.append(row)
            if name in ["Reference", "Final"]:
                quantiles = np.linspace(.001, .999, 300)
                density.extend((model, name, q, val) for q, val in zip(quantiles, np.quantile(terminal, quantiles)))
            if name == "Final" and model in ["Gaussian", "Student-t"]:
                for q in (.05, .25, .50, .75, .95):
                    fan.extend((model, i, q, val) for i, val in enumerate(
                        100000 * np.r_[1, np.quantile(wealth[:, :, number], q, axis=0)]
                    ))
    raw = np.concatenate(bootstrap_comparison) - 1
    recentered = pd.DataFrame(statistics).set_index(["model", "portfolio"]).loc["Recentered block bootstrap"]
    bridge = pd.DataFrame({"uncentered_mean": raw.mean(axis=0), "recentered_mean": recentered.mean_return},
                          index=PORTFOLIOS)
    return (pd.DataFrame(statistics), pd.DataFrame(density, columns=["model", "portfolio", "quantile", "return"]),
            pd.DataFrame(fan, columns=["model", "week", "quantile", "wealth_eur"]), bridge)
