"""PNG publication figures for the four parts of the research."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from .visualization import BLUE, COLORS, FORECAST, HISTORICAL, INK, MIXED


def publication_figures(output, views, forecasts, labels, metadata):
    """Render a concise public chart set directly from computed research tables."""
    assets = list(labels)
    table_dir = output / "tables"
    forecast_note = f"{metadata.label}, common closes through {metadata.last_observation}. Yahoo Finance and MSCI."
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.titlecolor": INK})

    def table(name, index=0, dates=False):
        return pd.read_csv(table_dir / f"{name}.csv", index_col=index, parse_dates=dates)

    def canvas(title, ncols=1):
        fig, ax = plt.subplots(1, ncols, figsize=(9.4, 5.3))
        fig.suptitle(title, x=.055, y=.96, ha="left", fontsize=16, weight="bold", color=INK)
        return fig, ax

    def save(fig, category, name, source):
        directory = output / "figures" / category
        directory.mkdir(parents=True, exist_ok=True)
        fig.text(.055, .025, source, fontsize=8, color="#516778")
        fig.tight_layout(rect=(.03, .065, .98, .91))
        fig.savefig(directory / f"{name}.png", dpi=300)
        plt.close(fig)

    def heat(frame, title, source, category, name, fmt=".1f"):
        fig, ax = canvas(title)
        data = frame.to_numpy(dtype=float)
        limit = np.nanmax(abs(data))
        color = ax.imshow(data, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=28, ha="right")
        ax.set_yticks(range(len(frame)), frame.index)
        for (i, j), value in np.ndenumerate(data):
            if np.isfinite(value):
                ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > .65 * limit else INK)
        fig.colorbar(color, ax=ax, pad=.025)
        save(fig, category, name, source)

    def lines(frame, title, category, filename, source, unit):
        fig, ax = canvas(title)
        for i, (name, values) in enumerate(frame.items()):
            ax.plot(frame.index, values, label=name, color=COLORS[i], lw=1.5)
        ax.legend(frameon=False, loc="best", ncol=2 if len(frame.columns) > 3 else 1)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=.22)
        ax.yaxis.set_major_formatter(PercentFormatter(1) if "EUR" not in unit else StrMethodFormatter("{x:,.0f}"))
        save(fig, category, filename, source)

    eligible = views.loc[views.eligible & views.asset_class.isin(assets)]
    matrix = eligible.pivot_table(index="institution", columns="asset_class", values="conviction", aggfunc="first")
    heat(matrix.reindex(columns=assets).rename(columns=labels), "Institutional views across eligible outlooks",
         FORECAST + " Grey or blank cells indicate no curated view.", "outlook", "conviction", ".0f")
    dbs = forecasts.loc[forecasts.id.eq("DBS") & forecasts.variable.isin(["eps_growth", "forward_pe"])]
    regions = dbs.pivot(index="region", columns="variable", values="point").dropna()
    fig, ax = canvas("2026 earnings forecasts and starting equity valuations")
    for i, (region, row) in enumerate(regions.iterrows()):
        ax.scatter(row.forward_pe, row.eps_growth / 100, color=COLORS[i], s=85)
        ax.annotate(region, (row.forward_pe, row.eps_growth / 100), xytext=(7, 7), textcoords="offset points")
    ax.margins(x=.22, y=.24)
    ax.set_xlabel("Forward price-to-earnings multiple")
    ax.set_ylabel("2026 earnings growth forecast")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "outlook", "earnings_vs_valuation", "DBS CIO Insights 1Q26, PDF p. 7.")

    expected = table("expected_returns").reindex(assets)
    fig, ax = canvas("Forecast disagreement and uncertainty allowance")
    positions = np.arange(len(assets))
    ax.barh(positions, expected.uncertainty, color=COLORS, alpha=.6, label="Optimization allowance")
    ax.scatter(expected.disagreement, positions, color=INK, s=30, label="Observed source disagreement", zorder=3)
    ax.set_yticks(positions, labels.values())
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "outlook", "forecast_dispersion", FORECAST + " EMEA has a single source and therefore no measured dispersion.")

    weights = pd.read_csv(output / "portfolios" / "portfolio_weights.csv", index_col=0)
    fig, ax = canvas("Portfolio allocations across optimization methods")
    weights.rename(columns=labels).plot.barh(stacked=True, color=COLORS, ax=ax, width=.7)
    ax.invert_yaxis()
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, -.10))
    save(fig, "construction", "allocation_comparison", MIXED)
    contribution = pd.read_csv(output / "portfolios" / "final_contributions.csv", index_col=0)
    fig, ax = canvas("Contributions to the final portfolio’s expected return")
    ax.barh(positions, contribution.return_contribution, color=COLORS)
    ax.set_yticks(positions, labels.values())
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Percentage points of annual expected EUR return")
    save(fig, "construction", "return_contributions", MIXED)
    sensitivity = table("robustness_cases")
    selected = sensitivity.loc[sensitivity.index.str.startswith("Risk ")]
    heat(selected[assets].rename(columns=labels) * 100, "Allocation by risk and uncertainty penalty (%)",
         MIXED + " All weights solve the corresponding efficient-frontier selection.", "construction", "aversion_sensitivity")
    perturbations = table("forecast_perturbations", index=None)
    fig, ax = canvas("Allocation changes when expected returns are perturbed")
    samples = list(perturbations.groupby("rule", sort=False))
    ax.boxplot([rows.one_way_change for _, rows in samples], tick_labels=[name for name, _ in samples],
               whis=(5, 95), showfliers=False, patch_artist=True, boxprops={"facecolor": "#B8D1E2"})
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("One-way weight change from each rule’s baseline")
    save(fig, "construction", "allocation_stability", MIXED + " Whiskers show the 5th and 95th percentiles.")

    hist = table("historical_wealth", dates=True)
    lines(hist * 100000, "Historical wealth replay for fixed portfolio weights", "historical", "historical_wealth",
          HISTORICAL + " Weekly rebalancing, zero trading costs.", "Portfolio value (EUR)")
    walk = table("walk_forward_wealth", dates=True)
    lines(walk * 100000, "Walk-forward allocation benchmarks", "historical", "walk_forward",
          HISTORICAL + " Monthly targets and estimated turnover costs.", "Portfolio value (EUR)")
    scenario = pd.read_csv(output / "scenarios" / "scenario_returns.csv", index_col=0)
    heat(scenario[["Reference", "Preliminary", "Final", "Maximum Sharpe", "Minimum variance"]] * 100,
         "Institution-supported scenarios and hypothetical stresses (%)", FORECAST,
         "historical", "scenario_heatmap")
    quantiles = table("simulation_quantiles", index=None)
    fig, ax = canvas("Terminal return distributions for the final allocation")
    for i, (name, rows) in enumerate(quantiles.loc[quantiles.portfolio.eq("Final")].groupby("model")):
        ax.plot(rows["return"], rows["quantile"], color=COLORS[i], label=name)
    ax.set(xlabel="Terminal annual return", ylabel="Cumulative probability")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "historical", "simulation_terminal_distribution", MIXED + " Simulated paths.")
    fan = table("simulation_wealth_fan", index=None)
    fan = fan.loc[fan.model.eq("Student-t")].pivot(index="week", columns="quantile", values="wealth_eur")
    fig, ax = canvas("Simulated wealth under Student-t weekly returns")
    ax.fill_between(fan.index, fan[.05], fan[.95], color=BLUE, alpha=.15, label="5th–95th percentiles")
    ax.fill_between(fan.index, fan[.25], fan[.75], color=BLUE, alpha=.30, label="25th–75th percentiles")
    ax.plot(fan.index, fan[.5], color=BLUE, lw=2, label="Median")
    ax.set(xlabel="Week", ylabel="Portfolio value (EUR)")
    ax.legend(frameon=False)
    save(fig, "historical", "simulation_wealth_fan", MIXED + " Initial capital EUR 100,000.")
    simulation = table("simulation_metrics", index=None)
    stress_tail = simulation.loc[simulation.model.eq("Student-t")].set_index("portfolio")
    fig, ax = canvas("Simulated terminal tail loss and intra-year drawdown")
    tail = stress_tail.assign(p05_drawdown_loss=-stress_tail.drawdown_p05)[["es_95", "es_99", "p05_drawdown_loss"]]
    tail.rename(columns={"es_95": "95% expected shortfall", "es_99": "99% expected shortfall",
                         "p05_drawdown_loss": "5th-percentile drawdown loss"}).plot.barh(ax=ax, color=COLORS[:3])
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=8)
    save(fig, "historical", "simulation_tail_risk", MIXED + " Student-t path model.")

    wealth = table("evaluation_2026_wealth", dates=True)
    columns = ["Reference", "Preliminary", "Final", "Maximum Sharpe", "Minimum variance", "Robust", "Maximum return"]
    lines(wealth[columns] - 1, f"{metadata.label} cumulative returns after costs", "evaluation", "realized_performance",
          forecast_note, "Cumulative return")
    dips = table("evaluation_2026_drawdowns", dates=True)
    lines(dips[["Reference", "Preliminary", "Final"]], f"{metadata.label} realized drawdowns", "evaluation",
          "realized_drawdown", forecast_note, "Drawdown")
    outcomes = table("evaluation_2026_forecasts").reindex(assets)
    fig, ax = canvas("Annual forecasts and realized asset returns")
    outcomes[["full_year_forecast", "realized"]].rename(index=labels, columns={
        "full_year_forecast": "Full-year forecast", "realized": metadata.label,
    }).plot.barh(ax=ax, color=["#BCCBDA", BLUE])
    ax.set_ylabel("")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "evaluation", "expected_vs_realized", forecast_note + " Horizon comparison is provisional for YTD.")
    fig, ax = canvas("Observed asset rankings and provisional forecast errors", 2)
    for i, asset in enumerate(assets):
        row = outcomes.loc[asset]
        ax[0].scatter(row.expected_rank, row.realized_rank, color=COLORS[i], s=65, label=labels[asset])
    ax[0].plot([1, 8], [1, 8], color="#AAB6C2", ls="--")
    ax[0].set(xlabel="Expected rank", ylabel="Realized rank", xticks=[1, 4, 8], yticks=[1, 4, 8])
    ax[1].barh(positions, outcomes.error_vs_elapsed_proxy, color=COLORS)
    ax[1].set_yticks(positions, labels.values(), fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Realized minus elapsed-horizon forecast proxy")
    ax[1].xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "evaluation", "forecast_errors_and_rankings", forecast_note)

    actual = table("evaluation_2026_metrics", index=[0, 1]).loc["month_end"]
    exante = pd.read_csv(output / "portfolios" / "portfolio_comparison.csv", index_col=0)
    fig, ax = canvas("Portfolio forecasts and realized risk–return", 2)
    for i, name in enumerate(columns):
        ax[0].scatter(exante.loc[name, "volatility"], exante.loc[name, "expected_return"], color=COLORS[i], label=name)
        ax[1].scatter(actual.loc[name, "volatility"], actual.loc[name, "cumulative_return"], color=COLORS[i], label=name)
    for axis, title in zip(ax, ("Ex ante · full-year return", f"Holdout · {metadata.label} return")):
        axis.set(title=title, xlabel="Annualized volatility")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "evaluation", "portfolio_risk_return", forecast_note + " Ex-ante inputs are frozen.")

    attribution = table("evaluation_2026_contributions", index=[0, 1, 2]).sort_index().loc[("month_end", "Final")]
    fig, ax = canvas(f"Asset contributions to the final portfolio’s {metadata.label} return")
    asset_returns = attribution.contribution.reindex([*assets, "transaction_cost"])
    ax.barh(np.arange(len(asset_returns)), asset_returns, color=[*COLORS, "#A5B6C5"])
    ax.set_yticks(np.arange(len(asset_returns)), [*labels.values(), "Transaction costs"])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Contribution to return (percentage points)")
    save(fig, "evaluation", "realized_attribution", forecast_note + " Contributions compound to net portfolio P&L.")
