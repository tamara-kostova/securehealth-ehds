"""
Is the copilot's answer correct? Compare what the generated code produced with a reference.

Each evaluation question carries `reference_sql`: one query, or a list of acceptable
queries, run as the permit's own database user on the same views the copilot sees.

The generated code may leave its answer in a variable (a DataFrame, a Series, a
dictionary or a single value) or only print it. An answer matches a reference when:

- it has the same number of rows,
- every reference column has a column in the answer with the same values (names, column
  order and extra columns do not matter), and
- the rows agree once those columns are paired up (row order does not matter).

Index levels count as columns, so a grouped Series such as `value_counts()` matches a
two-column reference. Integer reference values must match exactly; non-integer numbers
may differ by 0.05 or 0.1%, whichever is larger, so rounding an average to two decimals
still counts. Dates compare by day.

Printed output is only searched when the reference has at most `MAX_PRINTED_CELLS`
values: a short answer printed by the code is clear, but a long table could match by
coincidence, and pandas cuts the middle out of long tables when it prints them.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import re
from decimal import Decimal

import numpy as np
import pandas as pd

ABS_TOL = 0.05
REL_TOL = 1e-3
MAX_PRINTED_CELLS = 3
MAX_PAIRINGS = 2000

_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


# ── Values ────────────────────────────────────────────────────────────────────


def normalize(value):
    """A comparable form: float for numbers, 'YYYY-MM-DD' for dates, lower-case text."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, Decimal, np.integer, np.floating)):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, (pd.Timestamp, dt.datetime)):
        return None if pd.isna(value) else value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else pd.Timestamp(value).date().isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def values_equal(answer, reference) -> bool:
    """Compare two normalized values; `reference` decides how strict a number must be."""
    if isinstance(answer, float) and isinstance(reference, float):
        if reference.is_integer():
            return answer == reference
        return abs(answer - reference) <= max(ABS_TOL, REL_TOL * abs(reference))
    return answer == reference


def _sort_key(value):
    if value is None:
        return (2, "")
    if isinstance(value, float):
        return (0, value)
    return (1, value)


# ── Frames ────────────────────────────────────────────────────────────────────


def _columns(frame: pd.DataFrame) -> list[list]:
    return [[normalize(v) for v in frame.iloc[:, j]] for j in range(frame.shape[1])]


def _same_values(answer_col: list, reference_col: list) -> bool:
    a = sorted(answer_col, key=_sort_key)
    r = sorted(reference_col, key=_sort_key)
    return all(values_equal(x, y) for x, y in zip(a, r))


def _same_rows(answer_cols: list[list], reference_cols: list[list]) -> bool:
    a_rows = sorted(zip(*answer_cols), key=lambda row: [_sort_key(v) for v in row])
    r_rows = sorted(zip(*reference_cols), key=lambda row: [_sort_key(v) for v in row])
    return all(
        all(values_equal(x, y) for x, y in zip(a_row, r_row))
        for a_row, r_row in zip(a_rows, r_rows)
    )


def matching_columns(answer: pd.DataFrame, reference: pd.DataFrame) -> tuple | None:
    """Which column of `answer` holds each reference column, or None when it does not match.

    See the module docstring for what counts as a match.
    """
    if answer.shape[0] != reference.shape[0] or answer.shape[1] < reference.shape[1]:
        return None
    if reference.shape[1] == 0:
        return ()
    a_cols = _columns(answer)
    r_cols = _columns(reference)
    options = []
    for r_col in r_cols:
        found = [j for j, a_col in enumerate(a_cols) if _same_values(a_col, r_col)]
        if not found:
            return None
        options.append(found)
    for pairing in itertools.islice(itertools.product(*options), MAX_PAIRINGS):
        if len(set(pairing)) != len(pairing):
            continue
        if _same_rows([a_cols[j] for j in pairing], r_cols):
            return pairing
    return None


def frame_matches(answer: pd.DataFrame, reference: pd.DataFrame) -> bool:
    """True when `answer` holds the reference table (see the module docstring)."""
    return matching_columns(answer, reference) is not None


def ranked_in_order(references: list[pd.DataFrame], namespace: dict, before: set, by: str) -> bool:
    """For a ranking question: is a correct answer also sorted from highest to lowest?

    Correctness itself ignores row order. This is reported next to it for questions that
    ask for a "top N", where a reader expects the largest first. Only answers left in a
    variable can be checked. `by` is the reference column the ranking is on.
    """
    for reference in references:
        if by not in reference.columns:
            continue
        position = list(reference.columns).index(by)
        for value in candidate_values(namespace, before):
            for frame in _frames_from(value):
                pairing = matching_columns(frame, reference)
                if pairing is None:
                    continue
                ranked = [normalize(v) for v in frame.iloc[:, pairing[position]]]
                if all(
                    isinstance(a, float) and isinstance(b, float) and a >= b
                    for a, b in zip(ranked, ranked[1:])
                ):
                    return True
    return False


def _frames_from(value) -> list[pd.DataFrame]:
    """The tables a value could stand for: with and without its index as columns."""
    if isinstance(value, pd.DataFrame):
        frames = [value]
        if not isinstance(value.index, pd.RangeIndex) or value.index.name is not None:
            frames.append(value.reset_index())
        return frames
    if isinstance(value, pd.Series):
        return [value.reset_index(), value.to_frame()]
    if isinstance(value, dict):
        # One record ({"median": 11, "patients": 1115}) or a mapping ({1990: 12, ...}).
        if not value or any(isinstance(v, (dict, list, tuple, set)) for v in value.values()):
            return []
        if any(isinstance(v, (pd.DataFrame, pd.Series)) for v in value.values()):
            return [frame for v in value.values() for frame in _frames_from(v)]
        return [
            pd.DataFrame([list(value.values())]),
            pd.DataFrame({"key": list(value.keys()), "value": list(value.values())}),
        ]
    if isinstance(value, (list, tuple, set)) and all(
        isinstance(v, str) or not hasattr(v, "__len__") for v in value
    ):
        return [pd.DataFrame({"value": list(value)})]
    if normalize(value) is not None and not callable(value) and not hasattr(value, "__dict__"):
        return [pd.DataFrame({"value": [value]})]
    return []


def candidate_values(namespace: dict, before: set) -> list:
    """The values the generated code left behind: new, public, and not modules or functions."""
    found = []
    for name, value in namespace.items():
        if name in before or name.startswith("_") or callable(value):
            continue
        if isinstance(value, type(math)):  # a module
            continue
        found.append(value)
    return found


def _scalars_cover_row(scalars: list, reference: pd.DataFrame) -> bool:
    """A one-row reference answered by separate variables, e.g. `earliest, latest = ...`."""
    if reference.shape[0] != 1 or reference.shape[1] < 2:
        return False
    cells = [normalize(v) for v in reference.iloc[0]]
    values = [normalize(v) for v in scalars]
    for chosen in itertools.permutations(range(len(values)), len(cells)):
        if all(values_equal(values[i], cell) for i, cell in zip(chosen, cells)):
            return True
    return False


def printed_matches(stdout: str, reference: pd.DataFrame) -> bool:
    """A short reference whose every value appears in the printed output."""
    if reference.size == 0 or reference.size > MAX_PRINTED_CELLS:
        return False
    numbers = [float(t.replace(",", "")) for t in _NUMBER.findall(stdout or "")]
    dates = set(_DATE.findall(stdout or ""))
    text = (stdout or "").lower()
    for cell in (normalize(v) for v in reference.to_numpy().ravel()):
        if isinstance(cell, float):
            if not any(values_equal(n, cell) for n in numbers):
                return False
        elif isinstance(cell, str) and _DATE.fullmatch(cell):
            if cell not in dates:
                return False
        elif cell is None or cell not in text:
            return False
    return True


def judge(references: list[pd.DataFrame], namespace: dict, before: set, stdout: str) -> str:
    """Where a correct answer was found: 'variable', 'output', or '' when there is none."""
    values = candidate_values(namespace, before)
    scalars = [v for v in values if not isinstance(v, (pd.DataFrame, pd.Series, list, tuple, dict))]
    for reference in references:
        for value in values:
            if any(frame_matches(frame, reference) for frame in _frames_from(value)):
                return "variable"
        if _scalars_cover_row(scalars, reference):
            return "variable"
    for reference in references:
        if printed_matches(stdout, reference):
            return "output"
    return ""


def expand_top_n(frame: pd.DataFrame, n: int, by: str, drop_by: bool = False) -> list:
    """The acceptable top-n tables when rows tie at the cut-off.

    `frame` is a ranked reference that keeps every row tied at rank n (RANK() <= n), so
    it may have more than n rows. Every row above the tie must be in the answer, and any
    of the tied rows may fill the remaining places.
    """
    ordered = frame.sort_values(by, ascending=False).reset_index(drop=True)
    if len(ordered) <= n:
        choices = [ordered]
    else:
        cutoff = ordered[by].iloc[n - 1]
        above = ordered[ordered[by] > cutoff]
        tied = ordered[ordered[by] == cutoff]
        need = n - len(above)
        choices = [
            pd.concat([above, tied.iloc[list(rows)]], ignore_index=True)
            for rows in itertools.islice(itertools.combinations(range(len(tied)), need), 50)
        ]
    if drop_by:
        choices = [c.drop(columns=[by]) for c in choices]
    return choices


def reference_frames(conn, item: dict) -> list[pd.DataFrame]:
    """Run a question's reference query or queries on an open connection.

    `top_n` ({"n": 10, "by": "n", "drop_by": false}) marks ranked queries whose ties at
    the cut-off are expanded with `expand_top_n`.
    """
    from sqlalchemy import text

    sqls = item.get("reference_sql") or []
    if isinstance(sqls, str):
        sqls = [sqls]
    frames = [pd.read_sql(text(sql), conn) for sql in sqls]
    top_n = item.get("top_n")
    if not top_n:
        return frames
    return [
        choice
        for frame in frames
        for choice in expand_top_n(frame, top_n["n"], top_n["by"], top_n.get("drop_by", False))
    ]
