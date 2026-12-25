"""Arrange vowel-change records for inspection in a pandas DataFrame."""

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


def _corner_order(variable, n_starts, random_state):
    """Find row/column permutations by locally improving a circular target."""
    n_rows, n_cols = variable.shape
    count = int(variable.sum())
    if count == 0 or count == variable.size:
        return np.arange(n_rows), np.arange(n_cols)

    # Normalize both axes so the target has a quarter-circle shape regardless
    # of the table's aspect ratio. Give it as many cells as there are red cells.
    row_positions = (np.arange(n_rows) + 0.5) / n_rows
    col_positions = (np.arange(n_cols) + 0.5) / n_cols
    distance = row_positions[:, None] ** 2 + col_positions[None, :] ** 2
    target = np.zeros(variable.shape, dtype=float)
    closest = np.argsort(distance, axis=None, kind="stable")[:count]
    target.flat[closest] = 1.0
    # Break overlap ties in favor of cells closer to the corner. The total
    # bonus is < 0.1, so gaining one target cell always takes precedence.
    reward = target + 0.1 / variable.size * np.exp(-distance)

    rng = np.random.default_rng(random_state)
    best_score = -np.inf
    best_order = None
    for start in range(n_starts):
        if start == 0:
            rows = np.argsort(-variable.sum(axis=1), kind="stable")
            cols = np.argsort(-variable.sum(axis=0), kind="stable")
        else:
            rows = rng.permutation(n_rows)
            cols = rng.permutation(n_cols)
        arranged = variable[np.ix_(rows, cols)].astype(float)

        while True:
            # scores[i, j] is the reward if the current row i occupies slot j.
            row_scores = arranged @ reward.T
            row_diagonal = np.diag(row_scores)
            row_gains = (
                row_scores + row_scores.T
                - row_diagonal[:, None] - row_diagonal[None, :]
            )
            col_scores = arranged.T @ reward
            col_diagonal = np.diag(col_scores)
            col_gains = (
                col_scores + col_scores.T
                - col_diagonal[:, None] - col_diagonal[None, :]
            )
            row_gain, col_gain = row_gains.max(), col_gains.max()
            if max(row_gain, col_gain) <= 1e-12:
                break
            if row_gain >= col_gain:
                i, j = np.unravel_index(row_gains.argmax(), row_gains.shape)
                rows[[i, j]] = rows[[j, i]]
                arranged[[i, j], :] = arranged[[j, i], :]
            else:
                i, j = np.unravel_index(col_gains.argmax(), col_gains.shape)
                cols[[i, j]] = cols[[j, i]]
                arranged[:, [i, j]] = arranged[:, [j, i]]

        score = float((arranged * reward).sum())
        if score > best_score:
            best_score = score
            best_order = rows.copy(), cols.copy()
    return best_order


def organize_vowel_changes(records, *, n_starts=32, random_state=0):
    """Return a DataFrame of complete records, with variable cells near a corner.

    Rows are ``des_chg`` values and columns are ``vw0`` values. Each occupied
    cell holds the original record dictionary; each missing cell has its own
    empty dictionary. Records are neither copied nor modified.

    A Boolean matrix derived from these cells marks ``score < 1.0`` as variable.
    Row and column swaps maximize overlap with an upper-left quarter-circle
    target. Multiple starting orders improve this heuristic; a global optimum
    is not guaranteed. The default seed makes the ordering reproducible.

    ``n_starts`` must be a positive integer. Duplicate (des_chg, vw0) keys raise
    ValueError rather than silently discarding a record.
    """
    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")

    lookup = {}
    for record in records:
        key = record["des_chg"], record["vw0"]
        if key in lookup:
            raise ValueError(f"Duplicate (des_chg, vw0) combination: {key!r}")
        lookup[key] = record

    rows = sorted({key[0] for key in lookup})
    cols = sorted({key[1] for key in lookup})
    df = pd.DataFrame(
        [[lookup.get((row, col), {}) for col in cols] for row in rows],
        index=pd.Index(rows, name="des_chg"),
        columns=pd.Index(cols, name="vw0"),
        dtype=object,
    )
    if df.empty:
        return df

    variable = np.array([
        [bool(cell) and cell["score"] < 1.0 for cell in row]
        for row in df.to_numpy()
    ], dtype=bool)
    row_order, col_order = _corner_order(variable, n_starts, random_state)
    return df.iloc[row_order, col_order]


def export_vowel_change_html(df, filename="chg_table.html"):
    """Write a standalone HTML table with clickable, complete record popups.

    Display the most frequent plural vowel (the first in ``vw1`` on ties).
    Green means regular or missing; light red means ``score < 1.0``.
    The input DataFrame and its records are not modified.
    """
    table = ['<table id="changes"><thead><tr><th scope="col">des_chg / vw0</th>']
    for vowel in df.columns:
        table.append(f'<th scope="col">{escape(str(vowel))}</th>')
    table.append('</tr></thead><tbody>')
    for des_chg, row in df.iterrows():
        table.append(f'<tr><th scope="row">{escape(str(des_chg))}</th>')
        for vowel, record in row.items():
            most_frequent = max(record['vw1'], key=lambda v: len(record['vw1'][v])) if record else ''
            cell_class = 'variable' if record and record['score'] < 1.0 else 'regular'
            label = escape(f"{des_chg}; {vowel}: {most_frequent or 'missing'}. Show record.", quote=True)
            table.append(
                f'<td class="{cell_class}"><button type="button" '
                f'aria-label="{label}" data-record="{escape(str(record), quote=True)}">'
                f'{escape(most_frequent)}</button></td>'
            )
        table.append('</tr>')
    table.append('</tbody></table>')

    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Romanian noun vowel changes</title>
<style>
  body { margin: 24px; color: #17212b; font-family: system-ui, sans-serif; }
  h1 { font-size: 1.5rem; }
  .legend { display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 16px; }
  .legend span { padding: 6px 12px; border-radius: 4px; }
  .regular { background: #d7efdc; }
  .variable { background: #f8d7da; }
  .table-scroll { overflow: auto; max-height: 80vh; }
  table { border-spacing: 0; }
  th, td { border-right: 1px solid #b7c1bc; border-bottom: 1px solid #b7c1bc; }
  th { padding: 10px 12px; background: #eef1f4; white-space: nowrap; }
  thead th { position: sticky; top: 0; z-index: 2; }
  tbody th { position: sticky; left: 0; z-index: 1; text-align: left; }
  thead th:first-child { left: 0; z-index: 3; }
  td { padding: 0; text-align: center; }
  td button { display: block; min-width: 62px; width: 100%; min-height: 42px;
    border: 0; background: transparent; color: inherit; font: inherit; cursor: pointer; }
  td button:hover { background: #ffffff55; }
  td button:focus-visible { outline: 3px solid #2357ad; outline-offset: -3px; }
  dialog { width: min(900px, 85vw); max-height: 85vh; border: 1px solid #aeb8c2;
    border-radius: 8px; padding: 20px; }
  dialog::backdrop { background: #0007; }
  dialog h2 { margin-top: 0; }
  dialog pre { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 60vh;
    overflow: auto; font-size: 0.9rem; }
  dialog form { text-align: right; }
</style>
</head>
<body>
<h1>Romanian noun vowel changes</h1>
<p>Each cell shows the most frequent plural vowel. Click any cell to inspect its record.</p>
<div class="legend">
  <span class="regular">Regular (score = 1) or missing</span>
  <span class="variable">Variable (score &lt; 1)</span>
</div>
<div class="table-scroll">
""" + '\n'.join(table) + """
</div>
<dialog id="record-dialog" aria-labelledby="record-title">
  <h2 id="record-title">Record</h2>
  <pre id="record-data"></pre>
  <form method="dialog"><button autofocus>Close</button></form>
</dialog>
<script>
  const dialog = document.getElementById('record-dialog');
  document.getElementById('changes').addEventListener('click', (event) => {
    const cell = event.target.closest('button[data-record]');
    if (!cell) return;
    document.getElementById('record-data').textContent = cell.dataset.record;
    dialog.showModal();
  });
</script>
</body>
</html>
"""
    Path(filename).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    # filename = Path(__file__).parent / "train_data" / "work5.split.1.json"
    # with filename.open(encoding="utf-8") as handle:
    with open('./train_data/work5.split.1.json', 'r') as handle:
        records = json.load(handle)

    df = organize_vowel_changes(records)
    export_vowel_change_html(df, Path(__file__).parent / "chg_table.html")
