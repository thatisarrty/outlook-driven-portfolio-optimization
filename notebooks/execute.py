"""Build and execute the single research notebook from published pipeline artifacts."""

import argparse
from pathlib import Path
import sys

from nbclient import NotebookClient
from nbformat import v4 as nb
import nbformat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.run_paths import run_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", metavar="NAME", help="Render the notebook from a named run instead of the published outputs")
    args = parser.parse_args()
    try:
        output = run_output(args.run)
    except ValueError as error:
        parser.error(str(error))
    sections = [
        ("# Outlook-driven portfolio optimization\n\n"
         "## Abstract and research question\n"
         "Can institutional year-ahead outlooks produce better risk-adjusted results than a static allocation? "
         "We build a 2026 EUR portfolio with ex-ante controls, test its allocation sensitivity, and evaluate "
         "realized performance from a frozen portfolio artifact.",
         """from io import BytesIO
from pathlib import Path
import sys
import pandas as pd
from IPython.display import Image, Markdown, display
from PIL import Image as RasterImage

cwd = Path.cwd()
root = next(path for path in (cwd, *cwd.parents) if (path / 'src' / 'freeze.py').is_file())
sys.path.insert(0, str(root))
from src.freeze import read_frozen
from src.outlook_extraction import load_outlooks

output = root / '__STUDY_OUTPUT__'
tables = output / 'tables'
frozen = read_frozen(tables / 'frozen_portfolio.json')
study = frozen['portfolio']
meta = pd.read_csv(tables / 'evaluation_2026_summary.csv').iloc[0]
assert meta.freeze_sha256 == frozen['sha256']

def read(name, index=0):
    return pd.read_csv(tables / f'{name}.csv', index_col=index)

def figure(name):
    with RasterImage.open(output / 'figures' / f'{name}.png') as chart:
        chart.thumbnail((980, 600), RasterImage.Resampling.LANCZOS)
        preview = BytesIO()
        chart.save(preview, format='PNG', optimize=True)
    display(Image(data=preview.getvalue(), width=760))

performance = read('evaluation_2026_metrics', [0, 1]).loc['month_end']
f, b = performance.loc['Final'], performance.loc['Reference']
display(Markdown(f"**{meta.label} through {meta.last_observation}.** The final portfolio returned "
                 f"{f.cumulative_return:.2%} versus {b.cumulative_return:.2%} for the reference. "
                 f"Observed Sharpe was {f.sharpe:.2f} versus {b.sharpe:.2f}."))"""),
        ("## Investment mandate and forecast extraction\n"
         "The 31 December 2025 cutoff applies to all construction inputs. The portfolio is long-only and fully invested. "
         "The eight asset bounds and aggregate limits are frozen together. Pages are physical PDF pages, and the original "
         "reports remain private. Institutional growth, AI investment, valuation, gold demand, fiscal policy and rate "
         "disagreement are summarized in the research ledger.",
         """register, forecasts, views, scenarios = load_outlooks(study['cutoff'])
assert len(register) == register.eligible.sum() == 13
display(register[['institution', 'publication_date', 'eligible']])
display(pd.DataFrame(study['constraints']['assets'], index=['min', 'max']).T)
figure('outlook/conviction')"""),
        (r"""## Expected returns, historical market data and uncertainty

Forecast bridges use price targets, earnings and rerating, or starting yield and duration. USD quotation is converted once using $(1+r_{USD})S_0/S_1-1$, with $S$ in USD per EUR. Native EUR series remain in EUR. The 17% EMEA EPS estimate comes from one DBS regional observation. Its terminal valuation is a research assumption. Historical EUR risk uses weekly Ledoit–Wolf covariance. The uncertainty allowance is the greater of source dispersion and the asset-specific floor.""",
         """display(read('benchmark_mapping')[['ticker','currency','first_date','last_date']])
display(read('expected_returns')[['median','disagreement','institutional_inputs','uncertainty']].round(4))
display(read('emea_return_sensitivity')[['expected_eur_return']].round(4))
figure('01_expected_returns')"""),
        (r"""## Portfolio optimization and the corrected frontier

Independent mandate-constrained minimum-variance solves trace the upper frontier. We selected the frontier point with the highest tested value of $w^Tmu-2w^TSigma w-sqrt{sum_i(w_i u_i)^2}$ and checked it for dominance. The matched-return point, the raw robust optimizer and the preserved preliminary blend are shown for comparison.""",
         """weights = pd.DataFrame.from_dict(study['weights'], orient='index')[study['assets']]
display((weights.loc[['Reference','Preliminary','Matched preliminary return','Final']].T * 100).round(2))
display(pd.Series(study['efficiency']))
figure('04_frontier')"""),
        ("## Scenarios and historical evaluation\n"
         "The scenario set combines eight outlook-linked cases with explicit hypothetical severe shocks. The historical "
         "replay prices fixed exposures. The separate historical walk-forward study uses trailing inputs and executes "
         "generic allocations in the following holding period.",
         """scenario = pd.read_csv(output / 'scenarios' / 'scenario_returns.csv', index_col=0)
display(scenario[['Reference','Preliminary','Final']].round(4))
display(read('historical_metrics')[['annualized_return','volatility','max_drawdown']].round(4))
display(read('walk_forward_metrics', None).query('cost_bps == 10')[['strategy','annualized_return','volatility','turnover']].round(4))
figure('historical/walk_forward')"""),
        ("## Monte Carlo simulations and allocation robustness\n"
         "Gaussian, Student-t, recentered block bootstrap and forecast-uncertainty simulations use 50,000 seeded paths "
         "each. The analysis compares terminal expected shortfall and intra-year drawdowns. Parameter sensitivity "
         "changes covariance windows, forecast inputs, hedge assumptions and objective penalties. Forecast perturbations "
         "use the same draws across allocation rules.",
         """sim = read('simulation_metrics', [0,1]).xs('Final', level=1)
display(sim[['loss_probability','var_95','es_95','var_99','es_99','drawdown_p05']].round(4))
display(read('forecast_perturbations', None).groupby('rule').one_way_change.agg(['median','mean']).round(4))
figure('construction/allocation_stability')"""),
        ("## Actual 2026 evaluation\n"
         "Only the frozen workbook-independent allocation is evaluated in the separate holdout. The monthly "
         "implementation applies 10 bp to one-way turnover. Buy-and-hold is a sensitivity. Forecast versus YTD "
         "comparisons are provisional when the calendar year is incomplete.",
         """display(performance[['cumulative_return','volatility','sharpe','max_drawdown','excess_return']].round(4))
display(read('evaluation_2026_forecasts')[['full_year_forecast','realized','expected_rank','realized_rank']].round(4))
display(meta[['anchor','last_observation','correct_directions','correct_rank_pairs','pearson','spearman']])
figure('evaluation/realized_performance')"""),
        ("## Discussion, limitations and conclusion\n"
         "The eight asset observations share economic and currency exposures. Attribution measures realized sleeve "
         "contributions but cannot isolate forecasting skill. Source coverage varies, EMEA is single-source, covariance "
         "is estimation-dependent and the model has fixed duration, FX and transaction-cost assumptions. Available "
         "prices may contain retrospective revisions. The holdout is retrospective and covers one investment period.",
         """direction = 'outperformed' if f.cumulative_return > b.cumulative_return else 'underperformed'
risk_adjusted = 'higher' if f.sharpe > b.sharpe else 'lower'
display(Markdown(f"The revised portfolio **{direction}** the reference and had **{risk_adjusted}** observed "
                 "Sharpe in this holdout. The study leaves persistent forecast skill and the independent "
                 "benefit of forecast uncertainty unresolved."))"""),
    ]
    cells = []
    for narrative, code in sections:
        cells.extend([nb.new_markdown_cell(narrative),
                      nb.new_code_cell(code.replace("__STUDY_OUTPUT__", output.relative_to(ROOT).as_posix()))])
    notebook = nb.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
    NotebookClient(notebook, timeout=90, resources={"metadata": {"path": str(ROOT)}}).execute()
    notebook_path = output.parent / "notebooks" / "full_research.ipynb"
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, notebook_path)


if __name__ == "__main__":
    main()
