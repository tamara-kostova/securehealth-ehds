"""
Phase 3.5 — Permit-scoped Postgres projection.

For each granted permit this module creates a Postgres schema containing views
that expose ONLY the data the permit covers:
  - Only the permitted domains (Condition, Drug, Measurement, Visit, and Person for
    sex and year of birth)
  - Only patients who have one of the permitted concepts
  - Only rows within the permit's time window
  - person_id is NULL (anonymized) or md5(person_id || salt) (pseudonymized)

A dedicated Postgres user is created with SELECT on this schema only.
This is the EHDS Chapter IV data minimisation control — enforced in the DB,
not in application code.

For pseudonymized permits two more schemas are created so that standard OHDSI
tools can run under the permit:
  - permit_<id>_cdm      the same permitted rows, shaped as OMOP CDM tables
                         (person, observation_period, condition_occurrence,
                         drug_exposure, measurement) plus the vocabulary tables.
                         person_id is an integer pseudonym; direct identifiers and
                         source values are NULL.
  - permit_<id>_results  an empty schema the permit's user may write to, for cohort
                         tables and other intermediate results. Nothing leaves it
                         except through the output airlock.
"""

import secrets
import string

from sqlalchemy import text
from sqlalchemy.orm import Session

from apps.permit_service.models import PermitDB

DOMAIN_TABLE = {
    "Condition": "condition_occurrence",
    "Drug": "drug_exposure",
    "Measurement": "measurement",
    "Visit": "visit_occurrence",
}
DOMAIN_CONCEPT_COL = {
    "Condition": "condition_concept_id",
    "Drug": "drug_concept_id",
    "Measurement": "measurement_concept_id",
    "Visit": "visit_concept_id",
}
DOMAIN_DATE_COL = {
    "Condition": "condition_start_date",
    "Drug": "drug_exposure_start_date",
    "Measurement": "measurement_date",
    "Visit": "visit_start_date",
}
# Columns a simple view exposes besides the pseudonym, the concept and the date.
DOMAIN_EXTRA_COLS = {"Visit": ["visit_end_date"]}
# Demographics of the permitted patients. Not an event table: it has no concept filter
# and no time window, and it adds no patients of its own unless it is the only domain.
PERSON_DOMAIN = "Person"
PERSON_COLUMNS = ["gender_concept_id", "year_of_birth"]


def schema_name(permit_id: str) -> str:
    return "permit_" + permit_id.replace("-", "")[:20]


def user_name(permit_id: str) -> str:
    return "spe_" + permit_id.replace("-", "")[:20]


def cdm_schema_name(permit_id: str) -> str:
    return schema_name(permit_id) + "_cdm"


def results_schema_name(permit_id: str) -> str:
    return schema_name(permit_id) + "_results"


# CDM columns exposed per domain table. Everything not listed here is NULL in the view:
# provider, visit and source-value columns are outside a permit's scope, and source
# values can carry local codes or free text.
CDM_DOMAIN_COLUMNS = {
    "condition_occurrence": [
        "condition_occurrence_id",
        "person_id",
        "condition_concept_id",
        "condition_start_date",
        "condition_start_datetime",
        "condition_end_date",
        "condition_end_datetime",
        "condition_type_concept_id",
        "condition_status_concept_id",
        "stop_reason",
        "provider_id",
        "visit_occurrence_id",
        "visit_detail_id",
        "condition_source_value",
        "condition_source_concept_id",
        "condition_status_source_value",
    ],
    "drug_exposure": [
        "drug_exposure_id",
        "person_id",
        "drug_concept_id",
        "drug_exposure_start_date",
        "drug_exposure_start_datetime",
        "drug_exposure_end_date",
        "drug_exposure_end_datetime",
        "verbatim_end_date",
        "drug_type_concept_id",
        "stop_reason",
        "refills",
        "quantity",
        "days_supply",
        "sig",
        "route_concept_id",
        "lot_number",
        "provider_id",
        "visit_occurrence_id",
        "visit_detail_id",
        "drug_source_value",
        "drug_source_concept_id",
        "route_source_value",
        "dose_unit_source_value",
    ],
    "measurement": [
        "measurement_id",
        "person_id",
        "measurement_concept_id",
        "measurement_date",
        "measurement_datetime",
        "measurement_time",
        "measurement_type_concept_id",
        "operator_concept_id",
        "value_as_number",
        "value_as_concept_id",
        "unit_concept_id",
        "range_low",
        "range_high",
        "provider_id",
        "visit_occurrence_id",
        "visit_detail_id",
        "measurement_source_value",
        "measurement_source_concept_id",
        "unit_source_value",
        "unit_source_concept_id",
        "value_source_value",
    ],
}
# Columns that are blanked in the CDM views, with the type the CDM gives them.
CDM_NULLED = {
    "provider_id": "integer",
    "visit_occurrence_id": "integer",
    "visit_detail_id": "integer",
    "stop_reason": "varchar(20)",
    "sig": "text",
    "lot_number": "varchar(50)",
}
VOCABULARY_TABLES = ("concept", "concept_ancestor", "concept_relationship")
# OMOP type concept "EHR": the observation period is derived from recorded events.
OBSERVATION_PERIOD_TYPE_CONCEPT_ID = 32817


def integer_pseudonym_sql(safe_salt: str, column: str = "person_id") -> str:
    """SQL for a stable integer pseudonym of a person_id.

    OHDSI tools need an integer person_id. This takes the first 60 bits of the same
    salted md5 that the text pseudo_id is, so a person has matching pseudonyms in the
    permit's simple views and in its CDM views, and neither reveals the real id
    without the salt.
    """
    return f"('x' || substr(md5({column}::text || '{safe_salt}'), 1, 15))::bit(60)::bigint"


def _cdm_column(column: str, pseudonym: str) -> str:
    if column == "person_id":
        return f"{pseudonym} AS person_id"
    if column in CDM_NULLED:
        return f"NULL::{CDM_NULLED[column]} AS {column}"
    if column.endswith("_source_value"):
        return f"NULL::varchar(50) AS {column}"
    return column


def cdm_statements(
    permit_id: str,
    user: str,
    domains: list[str],
    patient_subquery: str,
    time_from: str,
    time_until: str,
    cids_sql: str | None,
    safe_salt: str,
) -> list[str]:
    """SQL that builds the CDM-shaped schema and the writable results schema.

    The CDM views apply exactly the row filters of the simple views: permitted domains,
    permitted persons, the time window, and the concept filter.
    """
    cdm = cdm_schema_name(permit_id)
    results = results_schema_name(permit_id)
    pseudonym = integer_pseudonym_sql(safe_salt)
    stmts = [f"CREATE SCHEMA IF NOT EXISTS {cdm}", f"CREATE SCHEMA IF NOT EXISTS {results}"]

    # Demographics only: year of birth without month/day, no location, provider or
    # source values.
    stmts.append(f"""CREATE OR REPLACE VIEW {cdm}.person AS
  SELECT
    {pseudonym} AS person_id,
    gender_concept_id,
    year_of_birth,
    NULL::integer AS month_of_birth,
    NULL::integer AS day_of_birth,
    NULL::timestamp AS birth_datetime,
    race_concept_id,
    ethnicity_concept_id,
    NULL::integer AS location_id,
    NULL::integer AS provider_id,
    NULL::integer AS care_site_id,
    NULL::varchar(50) AS person_source_value,
    NULL::varchar(50) AS gender_source_value,
    gender_source_concept_id,
    NULL::varchar(50) AS race_source_value,
    race_source_concept_id,
    NULL::varchar(50) AS ethnicity_source_value,
    ethnicity_source_concept_id
  FROM cdm.person
  WHERE person_id IN ({patient_subquery})""")

    event_selects = []
    for domain in domains:
        # Visits have a simple view only: the CDM views blank visit links, and a visit
        # table would need a visit pseudonym of its own.
        if domain not in DOMAIN_TABLE or DOMAIN_TABLE[domain] not in CDM_DOMAIN_COLUMNS:
            continue
        table = DOMAIN_TABLE[domain]
        concept_col = DOMAIN_CONCEPT_COL[domain]
        date_col = DOMAIN_DATE_COL[domain]
        concept_filter = (
            f"AND {concept_col} IN (\n"
            f"        SELECT descendant_concept_id FROM cdm.concept_ancestor\n"
            f"        WHERE ancestor_concept_id IN ({cids_sql})\n"
            f"        UNION SELECT unnest(ARRAY[{cids_sql}])\n"
            f"    )"
            if cids_sql
            else ""
        )
        columns = ",\n    ".join(_cdm_column(c, pseudonym) for c in CDM_DOMAIN_COLUMNS[table])
        stmts.append(f"""CREATE OR REPLACE VIEW {cdm}.{table} AS
  SELECT
    {columns}
  FROM cdm.{table}
  WHERE person_id IN ({patient_subquery})
    AND {date_col} BETWEEN '{time_from}' AND '{time_until}'
    {concept_filter}""")
        event_selects.append(f"SELECT person_id, {date_col} AS event_date FROM {cdm}.{table}")

    # One observation period per person, spanning the permitted events only. A person
    # with no permitted event in the window has no observation period.
    events = (
        " UNION ALL ".join(event_selects)
        if event_selects
        else "SELECT NULL::bigint AS person_id, NULL::date AS event_date WHERE FALSE"
    )
    stmts.append(f"""CREATE OR REPLACE VIEW {cdm}.observation_period AS
  SELECT
    ROW_NUMBER() OVER (ORDER BY person_id) AS observation_period_id,
    person_id,
    MIN(event_date) AS observation_period_start_date,
    MAX(event_date) AS observation_period_end_date,
    {OBSERVATION_PERIOD_TYPE_CONCEPT_ID} AS period_type_concept_id
  FROM ({events}) permitted_events
  GROUP BY person_id""")

    # The vocabulary is public reference data (the Discovery API serves it openly).
    for table in VOCABULARY_TABLES:
        stmts.append(f"CREATE OR REPLACE VIEW {cdm}.{table} AS SELECT * FROM cdm.{table}")

    stmts += [
        f"GRANT USAGE ON SCHEMA {cdm} TO {user}",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA {cdm} TO {user}",
        # The only place the permit's user can write: cohort tables and the like.
        f"GRANT USAGE, CREATE ON SCHEMA {results} TO {user}",
    ]
    return stmts


def _random_password(length: int = 24) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def create_projection(permit: PermitDB, db: Session, salt: str) -> tuple[str, str]:
    """
    Create a permit-scoped Postgres schema and user.
    Returns (db_user, db_password).
    """
    schema = schema_name(permit.permit_id)
    user = user_name(permit.permit_id)
    password = _random_password()
    scope = permit.data_scope
    concept_ids = [int(c) for c in scope.get("concept_ids", [])]
    time_from = scope.get("time_window_from")
    time_until = scope.get("time_window_until")
    domains = scope.get("domains", [])

    cids_sql = ", ".join(str(c) for c in concept_ids) if concept_ids else None

    # Patients scoped to the permitted domains only (data minimisation — EHDS Chapter IV).
    # Union across each permitted domain so a measurement-only permit never pulls patients
    # from condition_occurrence.
    # When concept_ids is empty, no cohort restriction — all patients in the domain are included.
    _patient_parts = []
    for _domain in domains:
        if _domain not in DOMAIN_TABLE:
            continue
        _table = DOMAIN_TABLE[_domain]
        _col = DOMAIN_CONCEPT_COL[_domain]
        if cids_sql:
            _patient_parts.append(
                f"SELECT DISTINCT person_id FROM cdm.{_table} "
                f"WHERE {_col} IN ("
                f"SELECT descendant_concept_id FROM cdm.concept_ancestor "
                f"WHERE ancestor_concept_id IN ({cids_sql}) "
                f"UNION SELECT unnest(ARRAY[{cids_sql}]))"
            )
        else:
            _patient_parts.append(f"SELECT DISTINCT person_id FROM cdm.{_table}")
    if _patient_parts:
        patient_subquery = " UNION ".join(_patient_parts)
    elif PERSON_DOMAIN in domains and not cids_sql:
        # Demographics alone, with no cohort restriction: every person.
        patient_subquery = "SELECT person_id FROM cdm.person"
    else:
        patient_subquery = "SELECT NULL::bigint AS person_id WHERE FALSE"

    safe_salt = salt.replace("'", "''")
    if permit.format == "pseudonymized":
        person_col = f"md5(person_id::text || '{safe_salt}') AS pseudo_id"
    else:
        person_col = "NULL::text AS pseudo_id"

    stmts = [
        f"CREATE SCHEMA IF NOT EXISTS {schema}",
        f"""DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{user}') THEN
    CREATE USER {user} WITH PASSWORD '{password}';
  END IF;
END $$""",
        # Always sync the password — handles re-provisioning where user exists
        # but was created with a different random password in a prior attempt.
        f"ALTER USER {user} WITH PASSWORD '{password}'",
    ]

    for domain in domains:
        if domain not in DOMAIN_TABLE:
            continue
        table = DOMAIN_TABLE[domain]
        concept_col = DOMAIN_CONCEPT_COL[domain]
        date_col = DOMAIN_DATE_COL[domain]
        view = domain.lower() + "s"

        concept_filter = (
            f"AND {concept_col} IN (\n"
            f"        SELECT descendant_concept_id FROM cdm.concept_ancestor\n"
            f"        WHERE ancestor_concept_id IN ({cids_sql})\n"
            f"        UNION SELECT unnest(ARRAY[{cids_sql}])\n"
            f"    )"
            if cids_sql
            else ""
        )
        extra = "".join(f",\n    {col}" for col in DOMAIN_EXTRA_COLS.get(domain, []))
        stmts.append(f"""CREATE OR REPLACE VIEW {schema}.{view} AS
  SELECT
    {person_col},
    {concept_col},
    {date_col}{extra}
  FROM cdm.{table}
  WHERE person_id IN ({patient_subquery})
    AND {date_col} BETWEEN '{time_from}' AND '{time_until}'
    {concept_filter}""")

    if PERSON_DOMAIN in domains:
        # Sex and year of birth only: no month or day of birth, location or source values.
        person_columns = ",\n    ".join(PERSON_COLUMNS)
        stmts.append(f"""CREATE OR REPLACE VIEW {schema}.persons AS
  SELECT
    {person_col},
    {person_columns}
  FROM cdm.person
  WHERE person_id IN ({patient_subquery})""")

    stmts += [
        f"GRANT USAGE ON SCHEMA {schema} TO {user}",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {user}",
        f"ALTER USER {user} SET search_path TO {schema}",
    ]

    # OHDSI tools join on person_id, so the CDM-shaped schema exists only where persons
    # can be linked: pseudonymized permits.
    if permit.format == "pseudonymized":
        stmts += cdm_statements(
            permit.permit_id,
            user,
            domains,
            patient_subquery,
            time_from,
            time_until,
            cids_sql,
            safe_salt,
        )

    for stmt in stmts:
        db.execute(text(stmt))
    db.commit()

    return user, password


def teardown_projection(permit_id: str, db: Session):
    """Drop the schema and user when the permit expires."""
    schema = schema_name(permit_id)
    user = user_name(permit_id)
    db.execute(text(f"DROP SCHEMA IF EXISTS {cdm_schema_name(permit_id)} CASCADE"))
    # CASCADE also removes the tables the permit's user created in the results schema,
    # which is what lets the user itself be dropped below.
    db.execute(text(f"DROP SCHEMA IF EXISTS {results_schema_name(permit_id)} CASCADE"))
    db.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
    db.execute(text(f"""
        DO $$ BEGIN
          IF EXISTS (SELECT FROM pg_roles WHERE rolname = '{user}') THEN
            DROP USER {user};
          END IF;
        END $$
    """))
    db.commit()
