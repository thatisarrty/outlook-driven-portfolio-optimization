# Outlook-driven portfolio optimization

## Abstract

Can institutional year-ahead outlooks produce a portfolio with superior risk-adjusted performance relative to a static benchmark? This retrospective study used the information available by 31 December 2025 to estimate returns for eight EUR asset sleeves. It selected a portfolio on the constrained efficient frontier using a penalty for forecast uncertainty. From **2026-01-02 to 2026-12-16**, the final portfolio returned **9.02%** versus **6.68%** for the reference after modeled trading costs. Its observed Sharpe ratio was **0.69** versus **0.51**. The comparison covers 238 common observations during one investment period.

The [closing results](#results-and-interpretation) explain what drove the outcome and what the study tells us about using institutional forecasts.

## Institutional market outlook

The eligible reports describe resilient global growth alongside tariff, fiscal and valuation risks. KKR, UBS, Deutsche Bank and Wells Fargo forecast US equity gains, while KKR and Vanguard highlight the sensitivity of richly valued US equities to the AI investment cycle. BNP Paribas AM and Mizuho discuss European fiscal expansion. Invesco and BNP identify relative valuation support outside the US. DBS reports 17% emerging EMEA earnings growth and 12.4× forward valuation, with substantial uncertainty over how those figures map onto the investable sleeve.

Many institutions anticipated Fed easing. UBS projected lower long yields, while Amundi and Crédit Agricole expected higher US 10-year yields. Amundi, DBS and Invesco discuss tight investment-grade spreads or the value of high-quality credit. UBS, Deutsche Bank and Wells Fargo supply terminal gold targets. Amundi and DBS discuss central-bank demand, while the point estimates for EUR/USD differ across reports.

[Source register and page references](output/tables/source_register.csv) · [Research audit](research/audit.md) · [Market outlook](research/market_outlook.md)

![Institutional views](output/figures/outlook/conviction.png)

## Data and point-in-time control

The numerical and qualitative ledger covers 13 institutional outlooks eligible by the cutoff. The `research/*.psv` records include page references, with publication dates and eligibility in the source register. Original institutional PDFs are excluded from redistribution. The source register records edition and independent-verification limits.

| Asset | Ticker | Provider | Currency |
| --- | --- | --- | --- |
| US equity | SPY | yahoo | USD |
| Europe equity | IEUR | yahoo | USD |
| Emerging EMEA equity | 123163 | msci | EUR |
| US sovereign bonds | IEF | yahoo | USD |
| US IG corporate bonds | LQD | yahoo | USD |
| EMU sovereign bonds | IEGA.AS | yahoo | EUR |
| EMU IG corporate bonds | IEAC.AS | yahoo | EUR |
| Gold | IAU | yahoo | USD |

Research risk uses adjusted ETF price series and the MSCI Emerging Markets EMEA EUR net-return index, with weekly observations from 2015 through 2025-12-31. USD-quoted market values are divided by USD per EUR once. Native EUR values are used directly. Some Yahoo quote histories have one-time or retrospective adjustments. ETF inception, FX convention and observation dates are validated, with data acquisition details in the [benchmark mapping](output/tables/benchmark_mapping.csv).

Construction writes the weights, pre-2026 input fingerprints, assumptions, expected returns and covariance to a [checksummed freeze](output/tables/frozen_portfolio.json). The evaluation stage reads the freeze and uses a separate 2026 cache. This is a retrospective, point-in-time-controlled out-of-sample evaluation. The timing controls emulate the information boundary of a live process, but this study had no live preregistration.

## Methodology

- **Forecasts.** The model uses the median EUR estimate across comparable institution-specific return bridges. An equity target gives $P_1/P_0 - 1 + d$. An earnings bridge gives $(1+g)(PE_1/PE_0)-1+d$. Gold uses USD terminal price targets. A bond bridge uses starting carry, minus duration times the rate change, plus approximate convexity, minus any spread-duration effect and assumed credit loss. USD returns translate with $(1+r_{USD})S_0/S_1-1$, where $S$ is USD per EUR.
- **Risk and disagreement.** Covariance uses Ledoit–Wolf shrinkage and 52× weekly covariance. The uncertainty allowance is the larger of cross-source standard deviation and a documented asset-specific floor. Forecast sources may be correlated. The diagonal penalty is a sensitivity assumption rather than an estimated joint distribution of institutional forecast errors.
- **Mandate.** EUR, fully invested, long-only, and unlevered. Equity exposure is 40%–70%, bonds 25%–55% and gold 5%–15%, with additional sleeve bounds in [the mandate checks](output/portfolios/all_compliance.csv).
- **Selection.** Solve minimum-variance problems across feasible expected-return targets and refine the best robust-utility regions. The score is $w^T\mu-2w^T\Sigma w-\sqrt{\sum_i (w_i u_i)^2}$. The portfolio with the highest tested score along the frontier is selected. An additional solve at the selected return reproduces its variance within tolerance. The code also tests for improvement at a higher-return target. See [the methods and assumptions](research/methodology.md).

## Portfolio construction results

The final allocation holds **70.00% equities, 25.00% bonds and 5.00% gold**. The equal-return frontier projection reduced preliminary estimated volatility from **10.63%** to **10.02%**. The final choice has a higher tested utility along the frontier than that projection. The unconstrained-by-frontier robust solution scores higher on its own objective and is preserved as a different choice.

| Asset | Reference | Preliminary | Final | Expected return | Institutional inputs | Volatility contribution |
| --- | --- | --- | --- | --- | --- | --- |
| US equity | 25.00% | 34.85% | 35.00% | 12.94% | 4 | 5.28% |
| Europe equity | 15.00% | 11.25% | 10.00% | 9.97% | 3 | 1.42% |
| Emerging EMEA equity | 10.00% | 18.90% | 25.00% | 17.70% | 1 | 3.70% |
| US sovereign bonds | 10.00% | 10.00% | 10.00% | 4.51% | 8 | 0.18% |
| US IG corporate bonds | 10.00% | 6.25% | 5.00% | 5.27% | 8 | 0.28% |
| EMU sovereign bonds | 10.00% | 6.25% | 5.00% | 3.54% | 5 | 0.05% |
| EMU IG corporate bonds | 10.00% | 6.25% | 5.00% | 3.23% | 5 | 0.11% |
| Gold | 10.00% | 6.25% | 5.00% | 6.73% | 3 | 0.17% |

| Portfolio | Expected return | Volatility | Sharpe | Robust score |
| --- | --- | --- | --- | --- |
| Reference | 8.83% | 9.04% | 0.75 | 5.52% |
| Minimum variance | 7.90% | 7.42% | 0.79 | 5.11% |
| Maximum return | 11.38% | 11.39% | 0.82 | 6.13% |
| Maximum Sharpe | 9.37% | 8.47% | 0.87 | 5.41% |
| Robust | 11.19% | 11.22% | 0.82 | 6.20% |
| Preliminary | 10.60% | 10.63% | 0.81 | 6.10% |
| Matched preliminary return | 10.60% | 10.02% | 0.86 | 5.92% |
| Final | 11.34% | 11.20% | 0.83 | 6.18% |

![Constrained frontier](output/figures/04_frontier.png)

## Historical analysis

The fixed-weight replay applies the reference, preliminary and final weights to pre-2026 weekly data. It measures exposure to past market moves. The walk-forward exercise trains each month on up to 156 preceding weekly observations and trades before the next observed holding return. It compares generic rolling strategies because comparable archived institutional panels are unavailable. Historical Sharpe and Sortino use a zero-return threshold for common coverage. Walk-forward turnover costs are one-way and initial allocations are assumed in place.

| Index | Annualized return | Volatility | Sharpe | Sortino | Max drawdown | Calmar |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | 7.21% | 9.16% | 0.81 | 1.14 | -19.96% | 0.36 |
| Preliminary | 7.94% | 10.79% | 0.76 | 1.06 | -23.14% | 0.34 |
| Final | 7.86% | 11.36% | 0.72 | 1.00 | -24.30% | 0.32 |

| Strategy | Annualized return | Volatility | Sharpe | Max drawdown | Turnover |
| --- | --- | --- | --- | --- | --- |
| Reference | 7.31% | 9.14% | 0.82 | -19.76% | 100.23% |
| Rolling minimum variance | 4.70% | 7.43% | 0.66 | -16.87% | 169.75% |
| Historical mean-variance | 7.88% | 10.12% | 0.80 | -20.49% | 514.98% |

[COVID, inflation and 2018 stress windows](output/tables/historical_stress.csv) · [Walk-forward rebalancing dates](output/tables/walk_forward_timing.csv) · [Transaction-cost sensitivity](output/tables/walk_forward_metrics.csv)

## Simulations and scenario analysis

Each model uses 50,000 paths. Gaussian and covariance-scaled Student-t draws sample weekly innovations. The bootstrap resamples joint blocks and recenters expected asset growth to the outlook. Forecast uncertainty is a correlated-through-time drift shock within each path, with independent asset shocks across the diagonal forecast uncertainty estimates. Terminal expected shortfall and intra-year maximum drawdown are different quantities.

| Model | Loss probability | Es 95 | Es 99 | Drawdown p05 | Terminal eur p50 |
| --- | --- | --- | --- | --- | --- |
| Gaussian | 18.40% | 12.09% | 17.93% | -15.51% | 110557.84 |
| Student-t | 18.01% | 12.39% | 18.68% | -15.72% | 110676.34 |
| Recentered block bootstrap | 16.80% | 16.37% | 25.61% | -20.45% | 111552.83 |
| Gaussian with forecast uncertainty | 19.35% | 12.50% | 18.02% | -15.73% | 110397.69 |

The worst final-portfolio scenario is **Hypothetical joint equity and bond selloff at -24.22%**. The joint selloff is hypothetical. The eight institutional cases and the added joint stresses use explicit assumptions and no assigned joint probabilities. The robustness exercise varies return inputs, equity–bond dependence, covariance, duration, FX and credit assumptions. Repeated perturbations measure each rule's one-way change from its own baseline. The preliminary blend's 25% fixed reference component mechanically scales changes in the robust weights by 0.75.

| Rule | Median | Mean | P95 |
| --- | --- | --- | --- |
| 75/25 rule | 15.43% | 16.30% | 31.99% |
| Classical utility | 20.00% | 19.48% | 42.75% |
| Efficient robust rule | 23.52% | 20.69% | 40.95% |
| Robust | 20.57% | 21.73% | 42.66% |

![Allocation stability](output/figures/construction/allocation_stability.png)

[Scenario assumptions](output/scenarios/scenario_assumptions.csv) · [Robustness cases](output/tables/robustness_cases.csv) · [EMEA sensitivity](output/tables/emea_return_sensitivity.csv)

## Actual 2026 out-of-sample results

**2026 YTD through 2026-12-16.** The common valuation anchor is 2025-12-31. The primary implementation rebalances monthly at 10 bp per unit of one-way turnover. Buy-and-hold is shown as a comparison. Daily annualized risk metrics are extrapolations from the observation window. Sharpe and Sortino use the frozen EUR cash proxy. The annual forecast and the realized YTD observations have different horizons. The elapsed-horizon error uses a constant compounded accrual proxy for comparison.

| Portfolio | Cumulative return | Volatility | Sharpe | Sortino | Max drawdown | Excess return | Tracking error | Information ratio | Buy and hold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | 6.68% | 10.62% | 0.51 | 0.73 | -5.78% | 0.00% | 0.00% | — | 6.37% |
| Minimum variance | 5.40% | 8.05% | 0.48 | 0.71 | -5.14% | -1.28% | 3.19% | -0.48 | 5.21% |
| Maximum return | 8.97% | 11.25% | 0.69 | 1.02 | -6.48% | 2.29% | 2.46% | 0.94 | 8.65% |
| Maximum Sharpe | 6.05% | 9.63% | 0.49 | 0.70 | -6.08% | -0.63% | 3.12% | -0.23 | 5.75% |
| Robust | 9.07% | 11.35% | 0.69 | 1.02 | -6.35% | 2.39% | 2.34% | 1.04 | 8.75% |
| Preliminary | 8.47% | 11.13% | 0.65 | 0.96 | -6.21% | 1.79% | 1.75% | 1.04 | 8.16% |
| Matched preliminary return | 7.19% | 11.73% | 0.51 | 0.74 | -6.72% | 0.51% | 2.64% | 0.24 | 6.81% |
| Final | 9.02% | 11.20% | 0.69 | 1.03 | -6.44% | 2.33% | 2.42% | 0.97 | 8.69% |

![Realized performance](output/figures/evaluation/realized_performance.png)

The model got **6 of 8** directions right. A rule forecasting gains for every sleeve got **6 of 8** directions right. The model also got **21 of 28** pairwise rankings right. Pearson correlation was **0.58** and Spearman rank correlation **0.69**. MAE and RMSE against the elapsed-horizon proxy were **4.08%** and **5.88%**. Eight correlated assets in one period offer limited evidence about forecasting skill.

| Asset | Full year forecast | Realized | Expected rank | Realized rank | Error vs elapsed proxy |
| --- | --- | --- | --- | --- | --- |
| US equity | 12.94% | 12.33% | 2.00 | 1.00 | -0.04% |
| Europe equity | 9.97% | 9.53% | 3.00 | 3.00 | -0.01% |
| Emerging EMEA equity | 17.70% | 10.43% | 1.00 | 2.00 | -6.48% |
| US sovereign bonds | 4.51% | 8.10% | 6.00 | 4.00 | 3.79% |
| US IG corporate bonds | 5.27% | 7.25% | 5.00 | 5.00 | 2.20% |
| EMU sovereign bonds | 3.54% | -0.35% | 7.00 | 7.00 | -3.74% |
| EMU IG corporate bonds | 3.23% | 0.74% | 8.00 | 6.00 | -2.35% |
| Gold | 6.73% | -7.55% | 4.00 | 8.00 | -14.00% |

## Results and interpretation

### Did the portfolio work?

The final allocation outperformed the reference by **+2.33 percentage points** in the 2026 YTD holdout. Its observed Sharpe was higher and its realized volatility was higher. Maximum drawdown was **-6.44%** versus **-5.78%** for the reference. Under buy-and-hold, net returns were **8.69%** and **6.37%**, respectively. **Robust** led the tested portfolios on cumulative return, and **Final** had the highest observed Sharpe.

Emerging EMEA equity and US equity contributed most to the final portfolio's active return. Europe equity was the largest drag. The final portfolio held **70% equities** versus **50%** for the reference, and the USD moved **+9.18%** in EUR terms. The attribution captures these exposures and leaves the independent effect of the institutional forecasts unresolved.

### What insight did the method add?

- **The frontier revealed a lower-risk way to target the same modeled return.** The equal-return projection reduced the preliminary allocation’s estimated volatility from 10.63% to 10.02%.
- **The sensitivity tests exposed concentration.** EMEA reached its 25% mandate cap. Its modeled expected return fell from 17.70% to -14.26% under the combined input stress. The hypothetical joint equity and bond selloff produced a -24.22% portfolio return.
- **Weights remained sensitive to forecast errors.** The efficient robust allocation moved more than classical utility in the median perturbation, 23.52% versus 20.00% one-way. The 75/25 blend moved 15.43%.

The study supports using institutional outlooks to make return assumptions explicit, compare feasible allocations, and design stress tests. One retrospective holdout leaves repeatable forecasting skill and the independent effect of the uncertainty penalty unresolved.

### Limitations

The inputs cover few independent sources with uneven coverage. EMEA relies on one earnings estimate and assumptions for the FX basis, multiple and dividends. Equity benchmark and forecast coverage differ. Portfolio estimates depend on proxy tracking, cash assumptions, historical covariance, rate and credit approximations, and analyst judgement. The FX hedge is an analytical overlay that omits basis and implementation frictions. The transaction-cost model omits taxes, bid–ask variation and market impact. Adjusted historical prices can be revised, the holdout is retrospective, and the original PDFs are unavailable from this repository.

## Reproduce the study

Python 3.13 was used for the published results. Run the following from the repository root after cloning.

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python main.py --run fresh --stage all --download --through 2026-12-16
python -m pytest
```

`--run fresh` acquires prices into `runs/fresh/data/`, freezes the pre-cutoff portfolio, evaluates the holdout, runs the calculation audit, and writes the report at `runs/fresh/README.md`. The output tables and figures are under `runs/fresh/output/`. The project excludes `runs/` from Git. Use the same `--run` name with any individual stage. To replay a completed run from its cache, omit `--download` and add `--offline`. Choose a new run name for another download vintage.

Open [the published notebook](notebooks/full_research.ipynb) from Jupyter. For an executed notebook of the new run, install `requirements-notebook.txt` and run `python notebooks/execute.py --run fresh`. `config/` holds assumptions and constraints, `research/` holds curated inputs, `src/` holds reusable code, and `output/` holds published tables and PNG charts. Raw price data, credentials, PDF reports and environments are excluded from redistribution. The [license](LICENSE) applies to original project code and documentation. Third-party material remains subject to its own terms.

The [calculation audit](output/tables/calculation_audit.csv) independently checks frontier optimality and replays portfolio accounting from cached prices. The published snapshot was verified with the original local caches. Reproduction from current provider downloads runs the same method on a new vintage. Provider revisions and availability can change the results. Exact replay of the published snapshot requires its original locally retained caches.
