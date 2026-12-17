"""Publish the empirical findings in a reproducible repository README."""

from os.path import relpath
from pathlib import Path

import pandas as pd

from .freeze import read_frozen
from .outlook_extraction import load_outlooks
from .publication_figures import publication_figures
from .reporting import md_table


def publish(root, *, output=None):
    """Render the research report using only checked pipeline artifacts."""
    if output is None:
        output = root / "output"
    report_root = output.parent
    published = report_root == root
    prefix = "" if published else Path(relpath(root, report_root)).as_posix() + "/"
    tables = output / "tables"
    frozen = read_frozen(tables / "frozen_portfolio.json")
    meta = pd.read_csv(tables / "evaluation_2026_summary.csv").iloc[0]
    if meta.freeze_sha256 != frozen["sha256"]:
        raise ValueError("Evaluation and construction describe different portfolios")
    artifact = frozen["portfolio"]
    labels = {asset: artifact["universe"][asset]["label"] for asset in artifact["assets"]}
    register, forecasts, views, _ = load_outlooks(artifact["cutoff"])
    refs = pd.concat([forecasts[["id", "page", "variable"]],
                      views[["id", "page", "asset_class"]].rename(columns={"asset_class": "variable"})])
    index = refs.groupby("id").agg(relevant_pages=("page", lambda x: ", ".join(map(str, sorted(set(x))))),
                                   curated_variables=("variable", lambda x: ", ".join(sorted(set(x)))))
    register.join(index, on="id").to_csv(tables / "source_register.csv", index=False)
    publication_figures(output, views, forecasts, labels, meta)
    expected = pd.read_csv(tables / "expected_returns.csv", index_col=0)
    portfolio_dir = output / "portfolios"
    weights = pd.read_csv(portfolio_dir / "portfolio_weights.csv", index_col=0)
    comparison = pd.read_csv(portfolio_dir / "portfolio_comparison.csv", index_col=0)
    contributions = pd.read_csv(portfolio_dir / "final_contributions.csv", index_col=0)
    allocation = weights.loc[["Reference", "Preliminary", "Final"]].T.join(
        expected[["median", "institutional_inputs"]]
    ).join(contributions[["volatility_contribution"]]).rename(index=labels, columns={"median": "expected_return"})
    allocation.index.name = "asset"
    exante = comparison[["expected_return", "volatility", "sharpe", "robust_score"]]
    actual = pd.read_csv(tables / "evaluation_2026_metrics.csv", index_col=[0, 1])
    primary = actual.loc["month_end"]
    secondary = actual.loc["buy_and_hold"]
    realized = primary[["cumulative_return", "volatility", "sharpe", "sortino", "max_drawdown", "excess_return",
                        "tracking_error", "information_ratio"]].copy()
    realized["buy_and_hold"] = secondary.cumulative_return
    expected_realized = pd.read_csv(tables / "evaluation_2026_forecasts.csv", index_col=0)
    naive_directions = int(expected_realized.realized.gt(0).sum())
    expected_realized = expected_realized[["full_year_forecast", "realized", "expected_rank", "realized_rank",
                                          "error_vs_elapsed_proxy"]].reindex(labels).rename(index=labels)
    expected_realized.index.name = "asset"
    benchmarks = pd.read_csv(tables / "benchmark_mapping.csv", index_col=0).loc[list(labels)]
    benchmarks = benchmarks[["ticker", "provider", "currency"]].rename(index=labels)
    historical = pd.read_csv(tables / "historical_metrics.csv", index_col=0)
    walk = pd.read_csv(tables / "walk_forward_metrics.csv")
    walk = walk.loc[walk.cost_bps.eq(artifact["rebalancing"]["cost_bps"])].set_index("strategy")
    sim = pd.read_csv(tables / "simulation_metrics.csv", index_col=[0, 1]).xs("Final", level="portfolio")
    stress = pd.read_csv(output / "scenarios" / "scenario_returns.csv", index_col=0)
    perturb = pd.read_csv(tables / "forecast_perturbations.csv")
    stability = perturb.groupby("rule").one_way_change.agg(
        median="median", mean="mean", p95=lambda values: values.quantile(.95),
    )
    robust_move = stability.loc["Efficient robust rule", "median"]
    classic_move = stability.loc["Classical utility", "median"]
    stability_comparison = "more" if robust_move > classic_move else "less"
    emea_downside = pd.read_csv(tables / "emea_return_sensitivity.csv", index_col=0)
    attr = pd.read_csv(tables / "evaluation_2026_contributions.csv", index_col=[0, 1, 2]).loc["month_end"]
    active = attr.contribution.unstack(0)["Final"] - attr.contribution.unstack(0)["Reference"]
    winners = [name for name in active.sort_values(ascending=False).index if name in labels][:2]
    weakest_asset = active.drop("transaction_cost").idxmin()
    groups = {name: weights.loc["Final", spec["assets"]].sum() for name, spec in artifact["constraints"]["groups"].items()}
    reference_equity = weights.loc["Reference", artifact["constraints"]["groups"]["Equities"]["assets"]].sum()
    final, ref = primary.loc["Final"], primary.loc["Reference"]
    winner = primary.cumulative_return.idxmax()
    best_sharpe = primary.sharpe.idxmax()
    abs_result = "outperformed" if final.cumulative_return > ref.cumulative_return else "underperformed"
    sharpe_result = "higher" if final.sharpe > ref.sharpe else "lower"
    risk_result = "higher" if final.volatility > ref.volatility else "lower"
    calendar_note = ("The annual forecast and the realized YTD observations have different horizons. "
                     "The elapsed-horizon error uses a constant compounded accrual proxy for comparison."
                     if meta.label.endswith("YTD") else "The realized returns cover the calendar-year holding period.")
    constraints = artifact["constraints"]
    source_link = (f"[Source register and page references](output/tables/source_register.csv) · "
                   f"[Research audit]({prefix}research/audit.md) · [Market outlook]({prefix}research/market_outlook.md)")
    vintage_note = "" if published else (
        "**Reproduction run.** This report uses newly acquired market data and its own frozen portfolio. "
        f"The [published study]({prefix}README.md) records the original data vintage.\n\n"
    )
    report = rf"""# Outlook-driven portfolio optimization

## Abstract

{vintage_note}Can institutional year-ahead outlooks produce a portfolio with superior risk-adjusted performance relative to a static benchmark? This retrospective study used the information available by 31 December 2025 to estimate returns for eight EUR asset sleeves. It selected a portfolio on the constrained efficient frontier using a penalty for forecast uncertainty. From **{meta.first_return} to {meta.last_observation}**, the final portfolio returned **{final.cumulative_return:.2%}** versus **{ref.cumulative_return:.2%}** for the reference after modeled trading costs. Its observed Sharpe ratio was **{final.sharpe:.2f}** versus **{ref.sharpe:.2f}**. The comparison covers {int(meta.trading_observations)} common observations during one investment period.

The [closing results](#results-and-interpretation) explain what drove the outcome and what the study tells us about using institutional forecasts.

## Institutional market outlook

The eligible reports describe resilient global growth alongside tariff, fiscal and valuation risks. KKR, UBS, Deutsche Bank and Wells Fargo forecast US equity gains, while KKR and Vanguard highlight the sensitivity of richly valued US equities to the AI investment cycle. BNP Paribas AM and Mizuho discuss European fiscal expansion. Invesco and BNP identify relative valuation support outside the US. DBS reports 17% emerging EMEA earnings growth and 12.4× forward valuation, with substantial uncertainty over how those figures map onto the investable sleeve.

Many institutions anticipated Fed easing. UBS projected lower long yields, while Amundi and Crédit Agricole expected higher US 10-year yields. Amundi, DBS and Invesco discuss tight investment-grade spreads or the value of high-quality credit. UBS, Deutsche Bank and Wells Fargo supply terminal gold targets. Amundi and DBS discuss central-bank demand, while the point estimates for EUR/USD differ across reports.

{source_link}

![Institutional views](output/figures/outlook/conviction.png)

## Data and point-in-time control

The numerical and qualitative ledger covers {len(register)} institutional outlooks eligible by the cutoff. The `research/*.psv` records include page references, with publication dates and eligibility in the source register. Original institutional PDFs are excluded from redistribution. The source register records edition and independent-verification limits.

{md_table(benchmarks)}

Research risk uses adjusted ETF price series and the MSCI Emerging Markets EMEA EUR net-return index, with weekly observations from 2015 through {artifact['history_end']}. USD-quoted market values are divided by USD per EUR once. Native EUR values are used directly. Some Yahoo quote histories have one-time or retrospective adjustments. ETF inception, FX convention and observation dates are validated, with data acquisition details in the [benchmark mapping](output/tables/benchmark_mapping.csv).

Construction writes the weights, pre-2026 input fingerprints, assumptions, expected returns and covariance to a [checksummed freeze](output/tables/frozen_portfolio.json). The evaluation stage reads the freeze and uses a separate 2026 cache. This is a retrospective, point-in-time-controlled out-of-sample evaluation. The timing controls emulate the information boundary of a live process, but this study had no live preregistration.

## Methodology

- **Forecasts.** The model uses the median EUR estimate across comparable institution-specific return bridges. An equity target gives $P_1/P_0 - 1 + d$. An earnings bridge gives $(1+g)(PE_1/PE_0)-1+d$. Gold uses USD terminal price targets. A bond bridge uses starting carry, minus duration times the rate change, plus approximate convexity, minus any spread-duration effect and assumed credit loss. USD returns translate with $(1+r_{{USD}})S_0/S_1-1$, where $S$ is USD per EUR.
- **Risk and disagreement.** Covariance uses Ledoit–Wolf shrinkage and 52× weekly covariance. The uncertainty allowance is the larger of cross-source standard deviation and a documented asset-specific floor. Forecast sources may be correlated. The diagonal penalty is a sensitivity assumption rather than an estimated joint distribution of institutional forecast errors.
- **Mandate.** EUR, fully invested, long-only, and unlevered. Equity exposure is {constraints['groups']['Equities']['limits'][0]:.0%}–{constraints['groups']['Equities']['limits'][1]:.0%}, bonds {constraints['groups']['Bonds']['limits'][0]:.0%}–{constraints['groups']['Bonds']['limits'][1]:.0%} and gold 5%–15%, with additional sleeve bounds in [the mandate checks](output/portfolios/all_compliance.csv).
- **Selection.** Solve minimum-variance problems across feasible expected-return targets and refine the best robust-utility regions. The score is $w^T\mu-2w^T\Sigma w-\sqrt{{\sum_i (w_i u_i)^2}}$. The portfolio with the highest tested score along the frontier is selected. An additional solve at the selected return reproduces its variance within tolerance. The code also tests for improvement at a higher-return target. See [the methods and assumptions]({prefix}research/methodology.md).

## Portfolio construction results

The final allocation holds **{groups['Equities']:.2%} equities, {groups['Bonds']:.2%} bonds and {groups['Gold']:.2%} gold**. The equal-return frontier projection reduced preliminary estimated volatility from **{comparison.loc['Preliminary', 'volatility']:.2%}** to **{comparison.loc['Matched preliminary return', 'volatility']:.2%}**. The final choice has a higher tested utility along the frontier than that projection. The unconstrained-by-frontier robust solution scores higher on its own objective and is preserved as a different choice.

{md_table(allocation, set(allocation) - {"institutional_inputs"})}

{md_table(exante, {"expected_return", "volatility", "robust_score"})}

![Constrained frontier](output/figures/04_frontier.png)

## Historical analysis

The fixed-weight replay applies the reference, preliminary and final weights to pre-2026 weekly data. It measures exposure to past market moves. The walk-forward exercise trains each month on up to {artifact['settings']['lookback_weeks']} preceding weekly observations and trades before the next observed holding return. It compares generic rolling strategies because comparable archived institutional panels are unavailable. Historical Sharpe and Sortino use a zero-return threshold for common coverage. Walk-forward turnover costs are one-way and initial allocations are assumed in place.

{md_table(historical[["annualized_return", "volatility", "sharpe", "sortino", "max_drawdown", "calmar"]], {"annualized_return", "volatility", "max_drawdown"})}

{md_table(walk[["annualized_return", "volatility", "sharpe", "max_drawdown", "turnover"]], {"annualized_return", "volatility", "max_drawdown", "turnover"})}

[COVID, inflation and 2018 stress windows](output/tables/historical_stress.csv) · [Walk-forward rebalancing dates](output/tables/walk_forward_timing.csv) · [Transaction-cost sensitivity](output/tables/walk_forward_metrics.csv)

## Simulations and scenario analysis

Each model uses {artifact['settings']['paths']:,} paths. Gaussian and covariance-scaled Student-t draws sample weekly innovations. The bootstrap resamples joint blocks and recenters expected asset growth to the outlook. Forecast uncertainty is a correlated-through-time drift shock within each path, with independent asset shocks across the diagonal forecast uncertainty estimates. Terminal expected shortfall and intra-year maximum drawdown are different quantities.

{md_table(sim[["loss_probability", "es_95", "es_99", "drawdown_p05", "terminal_eur_p50"]], {"loss_probability", "es_95", "es_99", "drawdown_p05"})}

The worst final-portfolio scenario is **{stress.Final.idxmin()} at {stress.Final.min():.2%}**. The joint selloff is hypothetical. The eight institutional cases and the added joint stresses use explicit assumptions and no assigned joint probabilities. The robustness exercise varies return inputs, equity–bond dependence, covariance, duration, FX and credit assumptions. Repeated perturbations measure each rule's one-way change from its own baseline. The preliminary blend's 25% fixed reference component mechanically scales changes in the robust weights by 0.75.

{md_table(stability, set(stability))}

![Allocation stability](output/figures/construction/allocation_stability.png)

[Scenario assumptions](output/scenarios/scenario_assumptions.csv) · [Robustness cases](output/tables/robustness_cases.csv) · [EMEA sensitivity](output/tables/emea_return_sensitivity.csv)

## Actual 2026 out-of-sample results

**{meta.label} through {meta.last_observation}.** The common valuation anchor is {meta.anchor}. The primary implementation rebalances monthly at {artifact['rebalancing']['cost_bps']} bp per unit of one-way turnover. Buy-and-hold is shown as a comparison. Daily annualized risk metrics are extrapolations from the observation window. Sharpe and Sortino use the frozen EUR cash proxy. {calendar_note}

{md_table(realized, set(realized) - {"sharpe", "sortino", "information_ratio"})}

![Realized performance](output/figures/evaluation/realized_performance.png)

The model got **{int(meta.correct_directions)} of {int(meta.assets)}** directions right. A rule forecasting gains for every sleeve got **{naive_directions} of {int(meta.assets)}** directions right. The model also got **{int(meta.correct_rank_pairs)} of {int(meta.rank_pairs)}** pairwise rankings right. Pearson correlation was **{meta.pearson:.2f}** and Spearman rank correlation **{meta.spearman:.2f}**. MAE and RMSE against the elapsed-horizon proxy were **{meta.mae_vs_elapsed_proxy:.2%}** and **{meta.rmse_vs_elapsed_proxy:.2%}**. Eight correlated assets in one period offer limited evidence about forecasting skill.

{md_table(expected_realized, {"full_year_forecast", "realized", "error_vs_elapsed_proxy"})}

## Results and interpretation

### Did the portfolio work?

The final allocation {abs_result} the reference by **{final.excess_return*100:+.2f} percentage points** in the {meta.label} holdout. Its observed Sharpe was {sharpe_result} and its realized volatility was {risk_result}. Maximum drawdown was **{final.max_drawdown:.2%}** versus **{ref.max_drawdown:.2%}** for the reference. Under buy-and-hold, net returns were **{secondary.loc['Final', 'cumulative_return']:.2%}** and **{secondary.loc['Reference', 'cumulative_return']:.2%}**, respectively. **{winner}** led the tested portfolios on cumulative return, and **{best_sharpe}** had the highest observed Sharpe.

{labels[winners[0]]} and {labels[winners[1]]} contributed most to the final portfolio's active return. {labels[weakest_asset]} was the largest drag. The final portfolio held **{groups['Equities']:.0%} equities** versus **{reference_equity:.0%}** for the reference, and the USD moved **{meta.usd_change_in_eur:+.2%}** in EUR terms. The attribution captures these exposures and leaves the independent effect of the institutional forecasts unresolved.

### What insight did the method add?

- **The frontier revealed a lower-risk way to target the same modeled return.** The equal-return projection reduced the preliminary allocation’s estimated volatility from {comparison.loc['Preliminary', 'volatility']:.2%} to {comparison.loc['Matched preliminary return', 'volatility']:.2%}.
- **The sensitivity tests exposed concentration.** EMEA reached its {weights.loc['Final', 'emea_equity']:.0%} mandate cap. Its modeled expected return fell from {expected.loc['emea_equity', 'median']:.2%} to {emea_downside.loc['EMEA combined downside', 'expected_eur_return']:.2%} under the combined input stress. The hypothetical joint equity and bond selloff produced a {stress.Final.min():.2%} portfolio return.
- **Weights remained sensitive to forecast errors.** The efficient robust allocation moved {stability_comparison} than classical utility in the median perturbation, {robust_move:.2%} versus {classic_move:.2%} one-way. The 75/25 blend moved {stability.loc['75/25 rule', 'median']:.2%}.

The study supports using institutional outlooks to make return assumptions explicit, compare feasible allocations, and design stress tests. One retrospective holdout leaves repeatable forecasting skill and the independent effect of the uncertainty penalty unresolved.

### Limitations

The inputs cover few independent sources with uneven coverage. EMEA relies on one earnings estimate and assumptions for the FX basis, multiple and dividends. Equity benchmark and forecast coverage differ. Portfolio estimates depend on proxy tracking, cash assumptions, historical covariance, rate and credit approximations, and analyst judgement. The FX hedge is an analytical overlay that omits basis and implementation frictions. The transaction-cost model omits taxes, bid–ask variation and market impact. Adjusted historical prices can be revised, the holdout is retrospective, and the original PDFs are unavailable from this repository.

## Reproduce the study

Python 3.13 was used for the published results. Run the following from the repository root after cloning.

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python main.py --run fresh --stage all --download --through {meta.requested_through}
python -m pytest
```

`--run fresh` acquires prices into `runs/fresh/data/`, freezes the pre-cutoff portfolio, evaluates the holdout, runs the calculation audit, and writes the report at `runs/fresh/README.md`. The output tables and figures are under `runs/fresh/output/`. The project excludes `runs/` from Git. Use the same `--run` name with any individual stage. To replay a completed run from its cache, omit `--download` and add `--offline`. Choose a new run name for another download vintage.

Open [the published notebook]({prefix}notebooks/full_research.ipynb) from Jupyter. For an executed notebook of the new run, install `requirements-notebook.txt` and run `python notebooks/execute.py --run fresh`. `config/` holds assumptions and constraints, `research/` holds curated inputs, `src/` holds reusable code, and `output/` holds published tables and PNG charts. Raw price data, credentials, PDF reports and environments are excluded from redistribution. The [license]({prefix}LICENSE) applies to original project code and documentation. Third-party material remains subject to its own terms.

The [calculation audit](output/tables/calculation_audit.csv) independently checks frontier optimality and replays portfolio accounting from cached prices. The published snapshot was verified with the original local caches. Reproduction from current provider downloads runs the same method on a new vintage. Provider revisions and availability can change the results. Exact replay of the published snapshot requires its original locally retained caches.
"""
    (report_root / "README.md").write_text(report, encoding="utf-8")
