"""Format numerical research tables for Markdown reports."""

import pandas as pd


def md_table(frame: pd.DataFrame, percentage: set[str] = frozenset()) -> str:
    """Render compact Markdown without an optional table dependency."""
    data = frame.reset_index()
    headers = [str(x).replace("_", " ").capitalize() for x in data.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in data.itertuples(index=False, name=None):
        display = []
        for key, value in zip(data.columns, row):
            if pd.isna(value):
                display.append("—")
            elif key in percentage:
                display.append(f"{(0 if abs(value) < .00005 else value):.2%}")
            elif isinstance(value, float):
                display.append(f"{value:.2f}")
            else:
                display.append(str(value).replace("|", " / "))
        lines.append("| " + " | ".join(display) + " |")
    return "\n".join(lines)
