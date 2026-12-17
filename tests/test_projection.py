"""
Unit tests for the permit-scoped Postgres projection generator.
These tests verify the SQL logic without hitting a real database.
"""

from unittest.mock import MagicMock, patch

from apps.permit_service.models import PermitDB
from apps.spe_provisioner.projection import (
    cdm_schema_name,
    create_projection,
    results_schema_name,
    schema_name,
    teardown_projection,
    user_name,
)


def make_permit(fmt="anonymized", domains=None, concept_ids=None):
    p = PermitDB()
    p.permit_id = "aaaabbbb-cccc-dddd-eeee-ffffgggghhhh"
    p.format = fmt
    p.data_scope = {
        "domains": domains or ["Condition", "Drug"],
        "concept_ids": concept_ids or [201826, 316866],
        "time_window_from": "2020-01-01",
        "time_window_until": "2024-12-31",
    }
    return p


def make_db():
    db = MagicMock()
    db.begin.return_value.__enter__ = MagicMock(return_value=None)
    db.begin.return_value.__exit__ = MagicMock(return_value=False)
    return db


# Schema / user naming


def test_schema_name_stable():
    assert schema_name("aaaabbbb-cccc-dddd-eeee-ffffgggghhhh") == "permit_aaaabbbbccccddddeeee"


def test_user_name_stable():
    assert user_name("aaaabbbb-cccc-dddd-eeee-ffffgggghhhh") == "spe_aaaabbbbccccddddeeee"


def test_schema_and_user_different():
    pid = "aaaabbbb-cccc-dddd-eeee-ffffgggghhhh"
    assert schema_name(pid) != user_name(pid)


# SQL generation


def _get_executed_sql(db) -> str:
    """Collect all SQL strings passed to db.execute()"""
    parts = []
    for c in db.execute.call_args_list:
        stmt = c[0][0]
        parts.append(str(stmt))
    return "\n".join(parts)


def test_anonymized_uses_null_pseudo_id():
    db = make_db()
    with patch("apps.spe_provisioner.projection._random_password", return_value="testpass"):
        create_projection(make_permit(fmt="anonymized"), db, salt="testsalt")
    sql = _get_executed_sql(db)
    assert "NULL::text AS pseudo_id" in sql
    assert "md5(" not in sql


def test_pseudonymized_uses_md5():
    db = make_db()
    with patch("apps.spe_provisioner.projection._random_password", return_value="testpass"):
        create_projection(make_permit(fmt="pseudonymized"), db, salt="testsalt")
    sql = _get_executed_sql(db)
    assert "md5(" in sql
    assert "testsalt" in sql


def test_schema_created():
    db = make_db()
    create_projection(make_permit(), db, salt="s")
    sql = _get_executed_sql(db)
    assert "CREATE SCHEMA IF NOT EXISTS permit_" in sql


def test_grants_issued():
    db = make_db()
    create_projection(make_permit(), db, salt="s")
    sql = _get_executed_sql(db)
    assert "GRANT USAGE ON SCHEMA" in sql
    assert "GRANT SELECT ON ALL TABLES" in sql


def test_condition_view_created_when_in_domains():
    db = make_db()
    create_projection(make_permit(domains=["Condition"]), db, salt="s")
    sql = _get_executed_sql(db)
    assert "conditions" in sql
    assert "condition_concept_id" in sql


def test_drug_view_not_created_when_not_in_domains():
    db = make_db()
    create_projection(make_permit(domains=["Condition"]), db, salt="s")
    sql = _get_executed_sql(db)
    assert "drug_exposure" not in sql


def test_concept_ids_in_patient_filter():
    db = make_db()
    create_projection(make_permit(concept_ids=[201826, 316866]), db, salt="s")
    sql = _get_executed_sql(db)
    assert "201826" in sql
    assert "316866" in sql


def test_time_window_in_view():
    db = make_db()
    create_projection(make_permit(), db, salt="s")
    sql = _get_executed_sql(db)
    assert "2020-01-01" in sql
    assert "2024-12-31" in sql


def test_teardown_drops_schema_and_user():
    db = make_db()
    teardown_projection("aaaabbbb-cccc-dddd-eeee-ffffgggghhhh", db)
    sql = _get_executed_sql(db)
    assert "DROP SCHEMA IF EXISTS permit_aaaabbbbccccddddeeee" in sql
    assert "DROP USER" in sql


# CDM-shaped projection for OHDSI tools

CDM = "permit_aaaabbbbccccddddeeee_cdm"
RESULTS = "permit_aaaabbbbccccddddeeee_results"


def _statements(db) -> list[str]:
    return [str(c[0][0]) for c in db.execute.call_args_list]


def _view(db, name: str) -> str:
    """The CREATE VIEW statement for one view of the CDM schema."""
    matches = [s for s in _statements(db) if f"VIEW {CDM}.{name} AS" in s]
    assert len(matches) == 1, f"expected one view {name}, found {len(matches)}"
    return matches[0]


def _pseudonymized(domains=None, concept_ids=None):
    db = make_db()
    with patch("apps.spe_provisioner.projection._random_password", return_value="testpw"):
        create_projection(
            make_permit(fmt="pseudonymized", domains=domains, concept_ids=concept_ids),
            db,
            "testsalt",
        )
    return db


def test_cdm_schema_names():
    pid = "aaaabbbb-cccc-dddd-eeee-ffffgggghhhh"
    assert cdm_schema_name(pid) == CDM
    assert results_schema_name(pid) == RESULTS


def test_anonymized_permit_gets_no_cdm_schema():
    db = make_db()
    with patch("apps.spe_provisioner.projection._random_password", return_value="testpw"):
        create_projection(make_permit(fmt="anonymized"), db, "testsalt")
    sql = _get_executed_sql(db)
    assert CDM not in sql
    assert RESULTS not in sql


def test_pseudonymized_permit_gets_cdm_and_results_schemas():
    sql = _get_executed_sql(_pseudonymized())
    assert f"CREATE SCHEMA IF NOT EXISTS {CDM}" in sql
    assert f"CREATE SCHEMA IF NOT EXISTS {RESULTS}" in sql


def test_cdm_person_id_is_a_salted_integer_pseudonym_everywhere():
    db = _pseudonymized()
    pseudonym = "('x' || substr(md5(person_id::text || 'testsalt'), 1, 15))::bit(60)::bigint"
    for view in ("person", "condition_occurrence", "drug_exposure"):
        assert f"{pseudonym} AS person_id" in _view(db, view)


def test_cdm_person_hides_birth_date_location_and_source_values():
    person = _view(_pseudonymized(), "person")
    for hidden in (
        "NULL::integer AS month_of_birth",
        "NULL::integer AS day_of_birth",
        "NULL::timestamp AS birth_datetime",
        "NULL::integer AS location_id",
        "NULL::varchar(50) AS person_source_value",
    ):
        assert hidden in person
    assert "year_of_birth" in person


def test_cdm_domain_views_hide_provider_visit_and_source_values():
    condition = _view(_pseudonymized(), "condition_occurrence")
    assert "NULL::integer AS provider_id" in condition
    assert "NULL::integer AS visit_occurrence_id" in condition
    assert "NULL::varchar(50) AS condition_source_value" in condition
    assert "condition_source_concept_id" in condition  # concept ids are kept


def test_cdm_only_has_tables_for_permitted_domains():
    db = _pseudonymized(domains=["Condition"])
    sql = _get_executed_sql(db)
    assert f"VIEW {CDM}.condition_occurrence AS" in sql
    assert f"VIEW {CDM}.drug_exposure AS" not in sql
    assert f"VIEW {CDM}.measurement AS" not in sql


def test_cdm_views_apply_the_permit_filters():
    db = _pseudonymized(domains=["Condition"], concept_ids=[201826])
    condition = _view(db, "condition_occurrence")
    assert "BETWEEN '2020-01-01' AND '2024-12-31'" in condition
    assert "ancestor_concept_id IN (201826)" in condition  # concept filter on rows
    # persons are limited to the permit's cohort in both the event and the person view
    assert (
        "WHERE person_id IN (SELECT DISTINCT person_id FROM cdm.condition_occurrence" in condition
    )
    assert "WHERE person_id IN (SELECT DISTINCT person_id FROM cdm.condition_occurrence" in _view(
        db, "person"
    )


def test_observation_period_is_derived_from_permitted_events_only():
    period = _view(_pseudonymized(domains=["Condition"]), "observation_period")
    assert f"FROM {CDM}.condition_occurrence" in period
    assert "drug_exposure" not in period
    assert "MIN(event_date)" in period and "MAX(event_date)" in period


def test_vocabulary_is_readable_in_the_cdm_schema():
    sql = _get_executed_sql(_pseudonymized())
    for table in ("concept", "concept_ancestor", "concept_relationship"):
        assert f"VIEW {CDM}.{table} AS SELECT * FROM cdm.{table}" in sql


def test_user_can_only_write_to_the_results_schema():
    statements = _statements(_pseudonymized())
    grants = [s for s in statements if s.startswith("GRANT")]
    assert f"GRANT USAGE, CREATE ON SCHEMA {RESULTS} TO spe_aaaabbbbccccddddeeee" in grants
    assert f"GRANT SELECT ON ALL TABLES IN SCHEMA {CDM} TO spe_aaaabbbbccccddddeeee" in grants
    create_grants = [g for g in grants if "CREATE" in g]
    assert create_grants == [f"GRANT USAGE, CREATE ON SCHEMA {RESULTS} TO spe_aaaabbbbccccddddeeee"]


def test_teardown_drops_the_cdm_and_results_schemas_too():
    db = make_db()
    teardown_projection("aaaabbbb-cccc-dddd-eeee-ffffgggghhhh", db)
    sql = _get_executed_sql(db)
    assert f"DROP SCHEMA IF EXISTS {CDM} CASCADE" in sql
    assert f"DROP SCHEMA IF EXISTS {RESULTS} CASCADE" in sql


# Visits and demographics

SIMPLE = schema_name("aaaabbbb-cccc-dddd-eeee-ffffgggghhhh")


def _simple_view(db, name: str) -> str:
    matches = [s for s in _statements(db) if f"VIEW {SIMPLE}.{name} AS" in s]
    assert len(matches) == 1, f"expected one view {name}, found {len(matches)}"
    return matches[0]


def _unrestricted(domains, fmt="pseudonymized"):
    """A permit with no concept restriction, as the evaluation permit has."""
    permit = make_permit(fmt=fmt, domains=domains)
    permit.data_scope["concept_ids"] = []
    db = make_db()
    with patch("apps.spe_provisioner.projection._random_password", return_value="testpw"):
        create_projection(permit, db, "testsalt")
    return db


def test_visit_domain_gets_a_visits_view_without_source_values():
    visits = _simple_view(_unrestricted(["Visit"]), "visits")
    assert "AS pseudo_id" in visits
    assert "visit_concept_id" in visits
    assert "visit_start_date" in visits and "visit_end_date" in visits
    assert "FROM cdm.visit_occurrence" in visits
    assert "BETWEEN '2020-01-01' AND '2024-12-31'" in visits
    # The encounter class is a source value; the visit type comes from the concept.
    assert "source_value" not in visits
    assert "provider_id" not in visits and "care_site_id" not in visits


def test_visits_are_not_added_to_the_cdm_schema():
    sql = _get_executed_sql(_unrestricted(["Condition", "Visit"]))
    assert f"VIEW {CDM}.condition_occurrence AS" in sql
    assert f"VIEW {CDM}.visit_occurrence AS" not in sql


def test_person_domain_exposes_sex_and_year_of_birth_only():
    persons = _simple_view(_unrestricted(["Condition", "Person"]), "persons")
    selected = persons.split("FROM cdm.person")[0]
    assert "AS pseudo_id" in selected
    assert "gender_concept_id" in selected and "year_of_birth" in selected
    for hidden in ("month_of_birth", "day_of_birth", "birth_datetime", "location_id", "race"):
        assert hidden not in selected
    assert "source_value" not in selected
    # Only the permit's patients: here, the ones with a condition record.
    assert "SELECT DISTINCT person_id FROM cdm.condition_occurrence" in persons


def test_persons_view_only_when_person_is_permitted():
    sql = _get_executed_sql(_unrestricted(["Condition"]))
    assert f"VIEW {SIMPLE}.persons AS" not in sql


def test_person_adds_no_patients_to_a_cohort_permit():
    # With a concept restriction the cohort comes from the event domains alone.
    db = make_db()
    create_projection(make_permit(domains=["Condition", "Person"]), db, salt="s")
    persons = _simple_view(db, "persons")
    assert "SELECT person_id FROM cdm.person)" not in persons
    assert "ancestor_concept_id IN (201826, 316866)" in persons


def test_person_alone_without_a_cohort_covers_every_person():
    persons = _simple_view(_unrestricted(["Person"], fmt="anonymized"), "persons")
    assert "WHERE person_id IN (SELECT person_id FROM cdm.person)" in persons
    assert "NULL::text AS pseudo_id" in persons


def test_permit_domains_match_what_the_projection_builds():
    from apps.spe_provisioner.projection import DOMAIN_TABLE, PERSON_DOMAIN
    from shared.models import PERMIT_DOMAINS

    assert set(PERMIT_DOMAINS) == set(DOMAIN_TABLE) | {PERSON_DOMAIN}


def test_an_unknown_domain_is_refused_when_a_permit_is_created():
    import pytest
    from pydantic import ValidationError

    from apps.permit_service.routers.permits import DataScopeIn

    scope = {"concept_ids": [], "time_window_from": "2020-01-01", "time_window_until": "2021-01-01"}
    assert DataScopeIn(domains=["Visit", "Person"], **scope).domains == ["Visit", "Person"]
    with pytest.raises(ValidationError):
        DataScopeIn(domains=["Condition", "Genomics"], **scope)
    with pytest.raises(ValidationError):
        DataScopeIn(domains=[], **scope)
