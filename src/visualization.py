"""Reproduce the core investment figures from construction outputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .risk_model import drawdown

COLORS = ["#245883", "#438FA2", "#427E6F", "#805BA5", "#B071A5", "#586B8B", "#607985", "#BC8533"]
INK, BLUE, GRID, RED = "#18324B", "#28689B", "#E0E7EE", "#A44045"
HISTORICAL = "Historical EUR ETF proxies and MSCI EM EMEA net total return, through December 2025."
FORECAST = "Eligible institutional outlooks and research assumptions, 31 December 2025 information cutoff."
MIXED = "Outlook-derived EUR returns and historical weekly EUR risk, 31 December 2025 information cutoff."


def construction_figures(output: Path, labels: dict, data: dict) -> None:
    """Render the core construction, risk, and scenario figures."""
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": GRID, "grid.color": GRID, "axes.axisbelow": True,
        "pdf.fonttype": 42, "figure.facecolor": "white", "font.size": 10,
    })

    def canvas(title, subtitle):
        fig, ax = plt.subplots(figsize=(9.4, 5.3))
        fig.text(.055, .925, title, size=17, weight="bold")
        fig.text(.055, .873, subtitle, size=10, color="#516778")
        return fig, ax

    def save(fig, name, source):
        fig.text(.055, .02, source, fontsize=8, color="#516778")
        fig.tight_layout(rect=(0.03, .065, .98, .83))
        path = figures / f"{name}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)

    positions = np.arange(len(labels))
    names = list(labels.values())
    expected = data["expected"]
    central = expected["median"].to_numpy()
    fig, ax = canvas("Expected EUR returns by asset class", "Calendar 2026 median estimates with model sensitivity ranges")
    ax.barh(positions, central, color=COLORS)
    ax.errorbar(central, positions, xerr=[central - expected.conservative, expected.optimistic - central],
                fmt="none", ecolor=INK, capsize=4, lw=1.2)
    ax.axvline(0, color=INK, lw=.7)
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlabel("EUR total return")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x")
    save(fig, "01_expected_returns", FORECAST)

    fig, ax = canvas("Final portfolio allocation", "Grey bands show permitted weights. Diamonds mark reference weights.")
    final = data["contributions"]
    reference = data["weights"].loc["Reference"]
    for i, row in enumerate(final.itertuples()):
        ax.hlines(i, row.minimum, row.maximum, color=GRID, lw=8)
        ax.scatter(reference.iloc[i], i, marker="D", s=83, facecolor="white", edgecolor=INK, zorder=3)
        ax.scatter(row.weight, i, color=COLORS[i], s=63, zorder=4)
        ax.text(row.maximum + .012, i, f"{row.weight:.2%}", va="center", size=9)
    ax.set_yticks(positions, names)
    ax.set_xlim(0, .58)
    ax.invert_yaxis()
    ax.set_xlabel("Portfolio weight")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x")
    save(fig, "02_final_weights", MIXED)

    fig, ax = canvas("Scenario returns in EUR", "Institution-supported cases and explicit hypothetical stresses")
    scenario = data["scenario_port"][["Reference", "Final"]]
    scenario.plot.barh(ax=ax, color=["#A5B6C5", BLUE], width=.76)
    ax.axvline(0, color=INK, lw=.7)
    ax.set_ylabel("")
    ax.set_xlabel("Modeled 12-month EUR return")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(frameon=False, loc="best")
    save(fig, "03_scenarios", FORECAST + " No joint scenario probabilities.")

    fig, ax = canvas("Constrained efficient frontier", "The final portfolio balances expected return, risk and forecast uncertainty")
    frontier = data["frontier"]
    ax.plot(frontier.volatility, frontier.expected_return, color=BLUE, lw=2)
    for color, (name, row) in zip(COLORS, data["comparison"].iterrows()):
        marker, size = {"Final": ("*", 190), "Preliminary": ("D", 74),
                        "Matched preliminary return": ("s", 68)}.get(name, ("o", 68))
        ax.scatter(row.volatility, row.expected_return, color=color, marker=marker, s=size,
                   edgecolor="white", label=name, zorder=5 if name == "Final" else 4)
    before, matched = data["comparison"].loc[["Preliminary", "Matched preliminary return"]].itertuples()
    ax.plot([before.volatility, matched.volatility], [before.expected_return, matched.expected_return],
            color="#8497A8", lw=1, ls="--", zorder=2)
    ax.set(xlabel="Annualized EUR volatility", ylabel="Expected 2026 EUR return")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(True)
    ax.legend(frameon=False, loc="best", ncol=2, fontsize=8)
    save(fig, "04_frontier", MIXED)

    weekly = data["weekly"].loc[:, list(labels)]
    fig, ax = canvas("What diversified the portfolio historically?",
                     "Correlation of weekly EUR returns across the eight assets")
    correlations = weekly.corr().to_numpy()
    matrix = ax.imshow(correlations, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    short_names = ["US equity", "Europe equity", "EMEA equity", "US gov't",
                   "US IG", "EMU gov't", "EMU IG", "Gold"]
    ax.set_xticks(positions, short_names, rotation=30, ha="right")
    ax.set_yticks(positions, names)
    ax.tick_params(length=0)
    for (row, column), value in np.ndenumerate(correlations):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) >= .65 else INK)
    fig.colorbar(matrix, ax=ax, pad=.025, ticks=[-1, -.5, 0, .5, 1], label="Correlation")
    save(fig, "05_historical_correlations", HISTORICAL)

    fig, ax = canvas("Where the final portfolio takes risk",
                     "Each asset’s share of estimated portfolio volatility versus its capital weight")
    volatility_share = final.volatility_contribution / data["comparison"].loc["Final", "volatility"]
    ax.barh(positions + .19, volatility_share, height=.33, color=COLORS, label="Share of volatility")
    ax.barh(positions - .19, final.weight, height=.33, color="#A5B6C5", label="Capital weight")
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of the total")
    ax.axvline(0, color=INK, lw=.7)
    ax.grid(axis="x")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "06_risk_contributions", MIXED + " Volatility shares use Euler contributions.")

    worst = data["scenario_port"]["Final"].idxmin()
    scenario_loss = data["scenario_asset"].loc[worst] * data["weights"].loc["Final"]
    fig, ax = canvas("What drives the worst modeled scenario?",
                     f"{worst} · Final portfolio return {scenario_loss.sum():+.2%}")
    ax.barh(positions, scenario_loss.reindex(labels), color=COLORS)
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to portfolio return (percentage points)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(0, color=INK, lw=.7)
    ax.grid(axis="x")
    save(fig, "07_worst_scenario_drivers", FORECAST + " Contributions use final portfolio weights.")

    fig, ax = canvas("How the allocations behaved in past selloffs",
                     "Historical replay of the final and reference weights, rebalanced weekly")
    portfolio_paths = weekly @ data["weights"].loc[["Reference", "Final"]].T
    dips = drawdown(portfolio_paths)
    ax.plot(dips.index, dips["Reference"], color="#8497A8", lw=1.35,
            label=f"Reference · deepest drawdown {dips['Reference'].min():.1%}")
    ax.plot(dips.index, dips["Final"], color=BLUE, lw=1.6,
            label=f"Final · deepest drawdown {dips['Final'].min():.1%}")
    ax.set_ylabel("Drawdown from prior peak")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "08_historical_drawdowns", HISTORICAL + " Fixed-allocation replay.")
