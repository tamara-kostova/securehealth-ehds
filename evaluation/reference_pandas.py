"""
A second, independent reference for every evaluation question, written in pandas.

`questions.json` holds the reference SQL that the evaluation judges against. This module
computes the same answers a different way: it loads the permit's views into DataFrames
and uses pandas and Python sets, with no SQL beyond `SELECT *`. `check_references.py`
requires the two to agree, which is the evidence that a reference is right and not just
one plausible reading written down once.

One entry per question family: (answer for the library and reworded questions, answer
for the transfer question). The reworded question asks for the same thing as the library
question in other words, so it shares its answer.
"""

from types import SimpleNamespace

import pandas as pd

VIEW_DATES = {
    "conditions": ["condition_start_date"],
    "drugs": ["drug_exposure_start_date"],
    "measurements": ["measurement_date"],
    "visits": ["visit_start_date", "visit_end_date"],
    "persons": [],
}
INPATIENT = 9201
EMERGENCY = 9203


def load_views(conn) -> SimpleNamespace:
    """Every permit view as a DataFrame, with dates parsed."""
    from sqlalchemy import text

    views = {}
    for name, dates in VIEW_DATES.items():
        frame = pd.read_sql(text(f"SELECT * FROM {name}"), conn)
        for column in dates:
            frame[column] = pd.to_datetime(frame[column])
        views[name] = frame
    return SimpleNamespace(**views)


def _per_year(frame, date, count=None):
    grouped = frame.groupby(frame[date].dt.year)
    return grouped[count].nunique() if count else grouped.size()


def _top(series, n=10):
    return series.sort_values(ascending=False, kind="stable").head(n)


def _patients(frame) -> set:
    return set(frame.pseudo_id)


def _date_range(frame, date):
    return pd.DataFrame({"earliest": [frame[date].min()], "latest": [frame[date].max()]})


def _by_sex(persons, patients):
    return persons[persons.pseudo_id.isin(patients)].gender_concept_id.value_counts()


def _by_decade(persons, patients=None):
    chosen = persons if patients is None else persons[persons.pseudo_id.isin(patients)]
    return (chosen.year_of_birth // 10 * 10).value_counts()


def _age_at_first(events, date, persons):
    first_year = events.groupby("pseudo_id")[date].min().dt.year.rename("year")
    joined = persons.set_index("pseudo_id").join(first_year, how="inner")
    return (joined.year - joined.year_of_birth).mean()


def _summary(*frames_and_concepts):
    rows = []
    for frame, concept in frames_and_concepts:
        row = [len(frame), frame.pseudo_id.nunique()]
        if concept:
            row.append(frame[concept].nunique())
        rows.append(row)
    return pd.DataFrame(rows)


def _first_gap_days(first, first_date, then, then_date):
    a = first.groupby("pseudo_id")[first_date].min()
    b = then.groupby("pseudo_id")[then_date].min()
    both = pd.concat([a, b], axis=1, join="inner")
    return (both[then_date] - both[first_date]).dt.days.mean()


def _inpatient(v):
    return v.visits[v.visits.visit_concept_id == INPATIENT]


FAMILIES = {
    "total_records": (lambda v: len(v.conditions), lambda v: len(v.visits)),
    "distinct_patients": (
        lambda v: len(_patients(v.drugs)),
        lambda v: len(_patients(v.visits)),
    ),
    "records_per_year": (
        lambda v: _per_year(v.conditions, "condition_start_date"),
        lambda v: _per_year(v.measurements, "measurement_date"),
    ),
    "top_concepts_by_records": (
        lambda v: _top(v.conditions.groupby("condition_concept_id").size()),
        lambda v: _top(v.drugs.groupby("drug_concept_id").size()),
    ),
    "patients_with_diagnosis": (
        lambda v: len(_patients(v.conditions[v.conditions.condition_concept_id == 40481087])),
        lambda v: len(_patients(v.conditions[v.conditions.condition_concept_id == 4251306])),
    ),
    "top_concepts_by_patients": (
        lambda v: _top(v.conditions.groupby("condition_concept_id").pseudo_id.nunique()),
        lambda v: _top(v.drugs.groupby("drug_concept_id").pseudo_id.nunique()),
    ),
    "patients_per_year": (
        lambda v: _per_year(v.drugs, "drug_exposure_start_date", "pseudo_id"),
        lambda v: _per_year(v.visits, "visit_start_date", "pseudo_id"),
    ),
    "patients_with_many_records": (
        lambda v: int((v.conditions.groupby("pseudo_id").size() >= 5).sum()),
        lambda v: int((v.visits.groupby("pseudo_id").size() >= 50).sum()),
    ),
    "date_range": (
        lambda v: _date_range(v.conditions, "condition_start_date"),
        lambda v: _date_range(v.measurements, "measurement_date"),
    ),
    "mean_records_per_patient": (
        lambda v: v.conditions.groupby("pseudo_id").size().mean(),
        lambda v: v.visits.groupby("pseudo_id").size().mean(),
    ),
    "median_records_per_patient": (
        lambda v: v.drugs.groupby("pseudo_id").size().median(),
        lambda v: v.visits.groupby("pseudo_id").size().median(),
    ),
    "patients_by_sex": (
        lambda v: v.persons.gender_concept_id.value_counts(),
        lambda v: _by_sex(v.persons, _patients(v.drugs)),
    ),
    "patients_by_birth_decade": (
        lambda v: _by_decade(v.persons),
        lambda v: _by_decade(v.persons, _patients(v.measurements)),
    ),
    "age_at_first_event": (
        lambda v: _age_at_first(v.conditions, "condition_start_date", v.persons),
        lambda v: _age_at_first(_inpatient(v), "visit_start_date", v.persons),
    ),
    "visits_by_type": (
        lambda v: v.visits.visit_concept_id.value_counts(),
        lambda v: v.visits.groupby("visit_concept_id").pseudo_id.nunique(),
    ),
    "inpatient_visits_per_year": (
        lambda v: _per_year(_inpatient(v), "visit_start_date"),
        lambda v: _per_year(v.visits[v.visits.visit_concept_id == EMERGENCY], "visit_start_date"),
    ),
    "patients_with_inpatient_visit": (
        lambda v: len(_patients(_inpatient(v))),
        lambda v: _by_sex(v.persons, _patients(_inpatient(v))),
    ),
    "patients_in_both_views": (
        lambda v: len(_patients(v.conditions) & _patients(v.drugs)),
        lambda v: len(_patients(v.measurements) & _patients(_inpatient(v))),
    ),
    "patients_in_one_view_only": (
        lambda v: len(_patients(v.conditions) - _patients(v.drugs)),
        lambda v: len(_patients(v.visits) - _patients(v.measurements)),
    ),
    "summary_table": (
        lambda v: _summary(
            (v.conditions, "condition_concept_id"),
            (v.drugs, "drug_concept_id"),
            (v.measurements, "measurement_concept_id"),
        ),
        lambda v: _summary(
            (v.conditions, None), (v.drugs, None), (v.measurements, None), (v.visits, None)
        ),
    ),
    "distribution_per_patient": (
        lambda v: v.drugs.groupby("pseudo_id").drug_concept_id.nunique().value_counts(),
        lambda v: _inpatient(v).groupby("pseudo_id").size().value_counts(),
    ),
    "days_between_first_events": (
        lambda v: _first_gap_days(
            v.conditions, "condition_start_date", v.drugs, "drug_exposure_start_date"
        ),
        lambda v: _first_gap_days(v.visits, "visit_start_date", v.measurements, "measurement_date"),
    ),
    "distinct_concepts_per_year": (
        lambda v: _per_year(v.conditions, "condition_start_date", "condition_concept_id"),
        lambda v: _per_year(v.drugs, "drug_exposure_start_date", "drug_concept_id"),
    ),
    "records_per_calendar_month": (
        lambda v: v.conditions.groupby(v.conditions.condition_start_date.dt.month).size(),
        lambda v: v.visits.groupby(v.visits.visit_start_date.dt.month).size(),
    ),
}


def pandas_answer(item: dict, views: SimpleNamespace):
    """The pandas answer to one question of questions.json or questions_multistep.json."""
    if item["id"] in MULTISTEP:
        return MULTISTEP[item["id"]](views)
    library, transfer = FAMILIES[item["family"]]
    return (transfer if item.get("variant") == "transfer" else library)(views)


# ── Multi-step questions (questions_multistep.json), one entry per question ──────────


def _ids(frame, column=None, value=None) -> set:
    if column is not None:
        frame = frame[frame[column] == value]
    return set(frame.pseudo_id)


def _first(frame, date):
    return frame.groupby("pseudo_id")[date].min()


def _men_more_drugs(v):
    men = v.persons[v.persons.gender_concept_id == 8507].pseudo_id
    drugs = v.drugs.groupby("pseudo_id").size().reindex(men, fill_value=0)
    conditions = v.conditions.groupby("pseudo_id").size().reindex(men, fill_value=0)
    return int((drugs > conditions).sum())


def _condition_after_first_inpatient(v):
    first = _first(_inpatient(v), "visit_start_date")
    c = v.conditions[v.conditions.condition_concept_id == 4251306]
    c = c[c.pseudo_id.isin(first.index)]
    return c[c.condition_start_date > c.pseudo_id.map(first)].pseudo_id.nunique()


def _drug_in_year_of_first_condition(v):
    first = _first(
        v.conditions[v.conditions.condition_concept_id == 4251306], "condition_start_date"
    )
    d = v.drugs[v.drugs.pseudo_id.isin(first.index)]
    same = d.drug_exposure_start_date.dt.year == d.pseudo_id.map(first).dt.year
    return d[same].pseudo_id.nunique()


def _share(v):
    users = _ids(v.drugs, "drug_concept_id", 1127433)
    return len(users & _ids(v.conditions, "condition_concept_id", 40481087)) / len(users)


MULTISTEP = {
    "m01": lambda v: len(
        set(
            v.persons[
                (v.persons.gender_concept_id == 8532) & (v.persons.year_of_birth < 1960)
            ].pseudo_id
        )
        & _ids(_inpatient(v))
    ),
    "m02": lambda v: _by_sex(v.persons, _ids(v.conditions, "condition_concept_id", 40481087)),
    "m03": lambda v: len(
        _ids(v.conditions, "condition_concept_id", 4251306)
        & _ids(v.drugs, "drug_concept_id", 44818179)
    ),
    "m04": lambda v: len(
        _ids(v.conditions, "condition_concept_id", 40481087)
        - _ids(v.visits, "visit_concept_id", EMERGENCY)
    ),
    "m05": lambda v: v.persons[v.persons.pseudo_id.isin(_ids(_inpatient(v)))].year_of_birth.mean(),
    "m06": _condition_after_first_inpatient,
    "m07": lambda v: int(
        (
            v.persons.year_of_birth.between(1980, 1989)
            & v.persons.pseudo_id.isin(_ids(v.measurements))
        ).sum()
    ),
    "m08": lambda v: _by_sex(
        v.persons,
        _ids(v.conditions, "condition_concept_id", 40481087) & _ids(_inpatient(v)),
    ),
    "m09": _share,
    "m10": _drug_in_year_of_first_condition,
    "m11": lambda v: _by_decade(v.persons, _ids(v.visits, "visit_concept_id", EMERGENCY)),
    "m12": _men_more_drugs,
}
