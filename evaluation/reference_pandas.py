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


def _emergency(v):
    return v.visits[v.visits.visit_concept_id == EMERGENCY]


def _nursing(v):
    return v.visits[v.visits.visit_concept_id == 42898160]


def _days(visits):
    return (visits.visit_end_date - visits.visit_start_date).dt.days


def _with_concepts(frame, concept, at_least) -> set:
    distinct = frame.drop_duplicates(["pseudo_id", concept]).pseudo_id.value_counts()
    return set(distinct[distinct >= at_least].index)


def _first_years(frame, date):
    return frame.groupby("pseudo_id")[date].min().dt.year.value_counts()


def _birth_year_by_sex(persons, patients):
    return (
        persons[persons.pseudo_id.isin(patients)].groupby("gender_concept_id").year_of_birth.mean()
    )


def _sex_and_decade(persons):
    decade = (persons.year_of_birth // 10 * 10).rename("decade")
    return persons.groupby([persons.gender_concept_id, decade]).size().reset_index(name="n")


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
    "patients_with_measurement": (
        lambda v: len(_patients(v.measurements[v.measurements.measurement_concept_id == 3000963])),
        lambda v: len(_patients(v.drugs[v.drugs.drug_concept_id == 1127433])),
    ),
    "one_concept_per_year": (
        lambda v: _per_year(
            v.measurements[v.measurements.measurement_concept_id == 3025315], "measurement_date"
        ),
        lambda v: _per_year(
            v.conditions[v.conditions.condition_concept_id == 4251306], "condition_start_date"
        ),
    ),
    "patients_with_many_concepts": (
        lambda v: len(_with_concepts(v.measurements, "measurement_concept_id", 40)),
        lambda v: len(_with_concepts(v.drugs, "drug_concept_id", 10)),
    ),
    "mean_distinct_dates_per_patient": (
        lambda v: v.measurements.groupby("pseudo_id").measurement_date.nunique().mean(),
        lambda v: v.drugs.groupby("pseudo_id").drug_exposure_start_date.nunique().mean(),
    ),
    "records_in_one_year": (
        lambda v: int((v.measurements.measurement_date.dt.year == 2020).sum()),
        lambda v: int((v.visits.visit_start_date.dt.year == 2020).sum()),
    ),
    "mean_length_of_stay": (
        lambda v: _days(_inpatient(v)).mean(),
        lambda v: _days(_nursing(v)).mean(),
    ),
    "long_stays": (
        lambda v: int((_days(_inpatient(v)) > 7).sum()),
        lambda v: len(_patients(_nursing(v)[_days(_nursing(v)) > 14])),
    ),
    "patients_with_repeat_visits": (
        lambda v: int((_inpatient(v).pseudo_id.value_counts() >= 2).sum()),
        lambda v: int((_emergency(v).pseudo_id.value_counts() >= 3).sum()),
    ),
    "first_events_per_year": (
        lambda v: _first_years(v.visits, "visit_start_date"),
        lambda v: _first_years(v.drugs, "drug_exposure_start_date"),
    ),
    "mean_birth_year_by_sex": (
        lambda v: v.persons.groupby("gender_concept_id").year_of_birth.mean(),
        lambda v: _birth_year_by_sex(v.persons, _patients(v.measurements)),
    ),
    "patients_born_in_range": (
        lambda v: int(v.persons.year_of_birth.isin(range(1950, 1970)).sum()),
        lambda v: int(
            ((v.persons.gender_concept_id == 8532) & (v.persons.year_of_birth >= 1990)).sum()
        ),
    ),
    "sex_by_birth_decade": (
        lambda v: _sex_and_decade(v.persons),
        lambda v: _sex_and_decade(v.persons[v.persons.pseudo_id.isin(_patients(_inpatient(v)))]),
    ),
}


def pandas_answer(item: dict, views: SimpleNamespace):
    """The pandas answer to one question of questions.json, questions_multistep.json or
    questions_steps.json."""
    if item["id"] in STEPS:
        return STEPS[item["id"]](views)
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


def _condition(v, concept) -> set:
    return _ids(v.conditions, "condition_concept_id", concept)


def _records_of(frame, patients):
    return frame[frame.pseudo_id.isin(patients)].pseudo_id.value_counts()


def _count_at_least(counts, n):
    return int((counts >= n).sum())


def _top_patients(frame, concept, patients):
    chosen = frame[frame.pseudo_id.isin(patients)].drop_duplicates(["pseudo_id", concept])
    return _top(chosen[concept].value_counts(), 5)


def _drug_after_first_condition(v):
    condition = _first(
        v.conditions[v.conditions.condition_concept_id == 40481087], "condition_start_date"
    )
    drug = _first(v.drugs[v.drugs.drug_concept_id == 1127433], "drug_exposure_start_date")
    both = condition.index.intersection(drug.index)
    return int((drug[both] >= condition[both]).sum())


def _age_at_first_drug_by_sex(v):
    persons = v.persons.set_index("pseudo_id")
    first = _first(v.drugs, "drug_exposure_start_date").dt.year
    age = first - persons.year_of_birth.reindex(first.index)
    return age.groupby(persons.gender_concept_id.reindex(first.index)).mean()


def _difference_in_condition_records(v):
    records = v.conditions.pseudo_id.value_counts()
    inpatient = records.index.isin(_ids(_inpatient(v)))
    return records[inpatient].mean() - records[~inpatient].mean()


def _measured_in_year_of_first_inpatient(v):
    first = _first(_inpatient(v), "visit_start_date").dt.year
    measured = set(zip(v.measurements.pseudo_id, v.measurements.measurement_date.dt.year))
    return sum((patient, year) in measured for patient, year in first.items())


def _condition_on_day_of_emergency(v):
    days = set(zip(_emergency(v).pseudo_id, _emergency(v).visit_start_date))
    records = zip(v.conditions.pseudo_id, v.conditions.condition_start_date)
    return len({patient for patient, day in records if (patient, day) in days})


def _per_patient(frame):
    return frame.groupby("pseudo_id").size().rename("n").reset_index()


# The steps that skills for supervised questions are built on (questions_steps.json).
STEPS = {
    "s01": lambda v: sorted(_ids(v.conditions, "condition_concept_id", 4281516)),
    "s02": lambda v: v.conditions[v.conditions.condition_concept_id == 4059634]
    .sort_values("condition_start_date")
    .drop_duplicates("pseudo_id")[["pseudo_id", "condition_start_date"]],
    "s03": lambda v: sorted(_ids(v.drugs, "drug_concept_id", 1115171)),
    "s04": lambda v: _per_patient(v.drugs[v.drugs.drug_concept_id == 19080128]),
    "s05": lambda v: sorted(_ids(v.measurements, "measurement_concept_id", 3012030)),
    "s06": lambda v: v.measurements.sort_values("measurement_date").drop_duplicates(
        "pseudo_id", keep="last"
    )[["pseudo_id", "measurement_date"]],
    "s07": lambda v: sorted(_ids(v.visits, "visit_concept_id", 581476)),
    "s08": lambda v: _per_patient(v.visits[v.visits.visit_concept_id == 9202]),
    "s09": lambda v: sorted(v.persons[v.persons.year_of_birth.isin(range(1960, 1980))].pseudo_id),
    "s10": lambda v: v.persons[v.persons.gender_concept_id == 8532][["pseudo_id", "year_of_birth"]],
}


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
    "m13": lambda v: _birth_year_by_sex(v.persons, _condition(v, 4251306)),
    "m14": lambda v: len(
        _condition(v, 40481087) & _ids(v.measurements, "measurement_concept_id", 3000963)
    ),
    "m15": lambda v: len(_ids(v.drugs, "drug_concept_id", 1127433) - _ids(_inpatient(v))),
    "m16": lambda v: _records_of(v.drugs, _ids(_inpatient(v))).mean(),
    "m17": lambda v: _records_of(v.visits, _condition(v, 4251306)).mean(),
    "m18": lambda v: len(_condition(v, 40481087) & _condition(v, 4251306) & _ids(_emergency(v))),
    "m19": lambda v: _by_sex(v.persons, _ids(_nursing(v))),
    "m20": _drug_after_first_condition,
    "m21": lambda v: _first_gap_days(
        _emergency(v).rename(columns={"visit_start_date": "emergency"}),
        "emergency",
        _inpatient(v).rename(columns={"visit_start_date": "inpatient"}),
        "inpatient",
    ),
    "m22": lambda v: len(_ids(v.measurements) & _ids(v.persons)) / len(v.persons),
    "m23": lambda v: _by_sex(v.persons, _ids(_inpatient(v)))
    / v.persons.gender_concept_id.value_counts(),
    "m24": lambda v: _count_at_least(
        _records_of(v.drugs, set(v.persons[v.persons.year_of_birth < 1950].pseudo_id)), 10
    ),
    "m25": lambda v: len(_ids(v.conditions) & _ids(v.drugs) & _ids(v.measurements)),
    "m26": lambda v: len(_ids(v.measurements) - _ids(_inpatient(v))),
    "m27": _age_at_first_drug_by_sex,
    "m28": lambda v: _first_years(
        _inpatient(v)[_inpatient(v).pseudo_id.isin(_condition(v, 4251306))], "visit_start_date"
    ),
    "m29": lambda v: _top_patients(v.conditions, "condition_concept_id", _ids(_inpatient(v))),
    "m30": lambda v: _top_patients(v.drugs, "drug_concept_id", _condition(v, 40481087)),
    "m31": lambda v: _records_of(v.conditions, _ids(_emergency(v))).median(),
    "m32": lambda v: len(
        _with_concepts(v.drugs, "drug_concept_id", 5)
        & _with_concepts(v.conditions, "condition_concept_id", 10)
    ),
    "m33": _difference_in_condition_records,
    "m34": lambda v: len(
        set(
            v.persons[
                (v.persons.gender_concept_id == 8507) & (v.persons.year_of_birth >= 1970)
            ].pseudo_id
        )
        & _ids(v.drugs, "drug_concept_id", 1713671)
    ),
    "m35": _measured_in_year_of_first_inpatient,
    "m36": _condition_on_day_of_emergency,
}
