#!/usr/bin/env python3
"""
Load ATHENA vocabulary CSVs into the cdm schema.

Usage:
  python sql/load_vocab.py --vocab synthea/vocab/

After loading, run --remap to fix concept_ids in the CDM clinical tables
(maps raw SNOMED/RxNorm codes stored by the ETL to proper OMOP concept IDs).

Full workflow:
  1. Download vocab from athena.ohdsi.org, unzip to synthea/vocab/
  2. python sql/load_vocab.py --vocab synthea/vocab/
  3. python sql/load_vocab.py --remap
  4. python sql/synthea_to_omop.py --csv synthea/output/csv/  (optional full re-ETL)
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv(Path(__file__).parent.parent / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://omop_admin:changeme@localhost:5433/omop")
engine = create_engine(DATABASE_URL)

# ATHENA CSV filename → target cdm table (only the tables we have in schema.sql)
VOCAB_FILES = {
    "CONCEPT.csv": "concept",
    "CONCEPT_RELATIONSHIP.csv": "concept_relationship",
    "CONCEPT_ANCESTOR.csv": "concept_ancestor",
}

# Column name mapping: ATHENA uses uppercase; our schema uses lowercase
COLUMN_MAP = {
    "CONCEPT_ID": "concept_id",
    "CONCEPT_NAME": "concept_name",
    "DOMAIN_ID": "domain_id",
    "VOCABULARY_ID": "vocabulary_id",
    "CONCEPT_CLASS_ID": "concept_class_id",
    "STANDARD_CONCEPT": "standard_concept",
    "CONCEPT_CODE": "concept_code",
    "VALID_START_DATE": "valid_start_date",
    "VALID_END_DATE": "valid_end_date",
    "INVALID_REASON": "invalid_reason",
    "CONCEPT_ID_1": "concept_id_1",
    "CONCEPT_ID_2": "concept_id_2",
    "RELATIONSHIP_ID": "relationship_id",
    "ANCESTOR_CONCEPT_ID": "ancestor_concept_id",
    "DESCENDANT_CONCEPT_ID": "descendant_concept_id",
    "MIN_LEVELS_OF_SEPARATION": "min_levels_of_separation",
    "MAX_LEVELS_OF_SEPARATION": "max_levels_of_separation",
}


# Columns the schema caps in length. ATHENA has a few longer values, so these go through
# a staging table and are cut to size; everything else is copied straight in.
TRUNCATED_COLUMNS = {"concept": {"concept_name": 255, "concept_code": 50}}

# ATHENA files are tab-separated with no quoting (names contain quote characters), dates
# written as YYYYMMDD, and empty fields for NULL.
COPY_OPTIONS = "WITH (FORMAT csv, DELIMITER E'\\t', HEADER true, QUOTE E'\\b', NULL '')"


def _columns(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    return [COLUMN_MAP.get(c, c.lower()) for c in header]


def load_vocab(vocab_dir: Path, tables: list[str] | None = None):
    """Bulk-load the ATHENA files with PostgreSQL COPY.

    COPY loads the roughly 27 million rows of a standard bundle in minutes; row-by-row
    inserts take about an hour.
    """
    for filename, table in VOCAB_FILES.items():
        if tables and table not in tables:
            continue
        csv_path = vocab_dir / filename
        if not csv_path.exists():
            print(f"  SKIP {filename} — not found at {csv_path}")
            continue

        print(f"  Loading {filename} → cdm.{table} ...", flush=True)
        columns = _columns(csv_path)
        column_list = ", ".join(columns)
        cuts = TRUNCATED_COLUMNS.get(table, {})

        raw = engine.raw_connection()
        try:
            with raw.cursor() as cur, open(csv_path, encoding="utf-8") as fh:
                cur.execute(f"TRUNCATE cdm.{table} CASCADE")
                if cuts:
                    staging = f"stage_{table}"
                    text_columns = ", ".join(f"{c} text" for c in columns)
                    cur.execute(f"CREATE TEMP TABLE {staging} ({text_columns}) ON COMMIT DROP")
                    cur.copy_expert(f"COPY {staging} ({column_list}) FROM STDIN {COPY_OPTIONS}", fh)
                    select = ", ".join(f"left({c}, {cuts[c]})" if c in cuts else c for c in columns)
                    casts = ", ".join(
                        f"s.{c}::date" if c.endswith("_date") else f"s.{c}" for c in columns
                    )
                    cur.execute(
                        f"INSERT INTO cdm.{table} ({column_list}) "
                        f"SELECT {casts} FROM (SELECT {select} FROM {staging}) s "
                        f"({column_list})"
                    )
                else:
                    cur.copy_expert(
                        f"COPY cdm.{table} ({column_list}) FROM STDIN {COPY_OPTIONS}", fh
                    )
                cur.execute(f"SELECT COUNT(*) FROM cdm.{table}")
                total = cur.fetchone()[0]
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()
        print(f"  {total:,} rows loaded into cdm.{table}", flush=True)
        if table == "concept":
            # Tells the Synthea ETL not to replace the vocabulary with its stand-in.
            with engine.begin() as conn:
                conn.execute(
                    text("CREATE TABLE IF NOT EXISTS cdm.etl_state (key text PRIMARY KEY)")
                )
                conn.execute(
                    text(
                        "INSERT INTO cdm.etl_state (key) VALUES ('athena_vocabulary') "
                        "ON CONFLICT DO NOTHING"
                    )
                )

    print("\nVocabulary load complete.")
    _print_counts()


# (table, standard concept column, source concept column, vocabulary of the source
#  codes, SQL expression for the source code as text; {t} is the table alias prefix)
REMAPS = [
    (
        "condition_occurrence",
        "condition_concept_id",
        "condition_source_concept_id",
        "SNOMED",
        "{t}condition_concept_id::text",
    ),
    (
        "drug_exposure",
        "drug_concept_id",
        "drug_source_concept_id",
        "RxNorm",
        "{t}drug_concept_id::text",
    ),
    # LOINC codes are not integers, so the ETL keeps them in measurement_source_value.
    (
        "measurement",
        "measurement_concept_id",
        "measurement_source_concept_id",
        "LOINC",
        "{t}measurement_source_value",
    ),
]


def remap_concept_ids(force: bool = False):
    """
    The Synthea ETL stored raw SNOMED/RxNorm codes directly as concept_ids, and LOINC
    codes in measurement_source_value. After loading ATHENA, replace them with OMOP
    concept IDs:

      *_source_concept_id  the concept for the source code itself (0 if ATHENA has none)
      *_concept_id         the standard concept: the source concept when it is standard,
                           otherwise the standard concept it "Maps to" (0 if there is none)

    A code that cannot be mapped becomes 0, the OMOP convention for "no matching
    concept". Left as it was, a raw code could collide with an unrelated concept_id.

    The step rewrites the columns it reads, so it runs once; a marker table stops a
    second run from treating concept IDs as codes.
    """
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS cdm.etl_state (key text PRIMARY KEY)"))
        done = conn.execute(
            text("SELECT 1 FROM cdm.etl_state WHERE key = 'concepts_remapped'")
        ).first()
    if done and not force:
        print("Concept IDs are already remapped (re-run the Synthea ETL first, or use --force).")
        return

    print("Remapping concept IDs to OMOP standard IDs ...")
    with engine.begin() as conn:
        for table, std_col, src_col, vocab, code in REMAPS:
            result = conn.execute(text(f"""
                UPDATE cdm.{table} AS t
                SET {src_col} = COALESCE(m.source_id, 0),
                    {std_col} = COALESCE(m.standard_id, 0)
                FROM (
                    SELECT codes.code,
                           s.concept_id AS source_id,
                           CASE WHEN s.standard_concept = 'S' THEN s.concept_id
                                ELSE maps.concept_id_2 END AS standard_id
                    FROM (SELECT DISTINCT {code.format(t="")} AS code FROM cdm.{table}) codes
                    LEFT JOIN cdm.concept s
                           ON s.vocabulary_id = '{vocab}' AND s.concept_code = codes.code
                    LEFT JOIN LATERAL (
                        SELECT r.concept_id_2
                        FROM cdm.concept_relationship r
                        JOIN cdm.concept c2
                          ON c2.concept_id = r.concept_id_2 AND c2.standard_concept = 'S'
                        WHERE r.concept_id_1 = s.concept_id
                          AND r.relationship_id = 'Maps to'
                          AND r.invalid_reason IS NULL
                        ORDER BY r.concept_id_2
                        LIMIT 1
                    ) maps ON s.standard_concept IS DISTINCT FROM 'S'
                ) m
                WHERE {code.format(t="t.")} = m.code
            """))
            mapped = conn.execute(
                text(f"SELECT COUNT(*) FROM cdm.{table} WHERE {std_col} <> 0")
            ).scalar()
            print(
                f"  cdm.{table}: {result.rowcount:,} rows processed, "
                f"{mapped:,} with a standard concept, {result.rowcount - mapped:,} set to 0"
            )
        conn.execute(
            text(
                "INSERT INTO cdm.etl_state (key) VALUES ('concepts_remapped') "
                "ON CONFLICT DO NOTHING"
            )
        )

    print("\nRemap complete.")
    _print_counts()


def _print_counts():
    with engine.connect() as conn:
        for tbl in ("concept", "concept_ancestor", "concept_relationship"):
            n = conn.execute(text(f"SELECT COUNT(*) FROM cdm.{tbl}")).scalar()
            print(f"  cdm.{tbl}: {n:,} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load ATHENA vocabulary into cdm schema")
    parser.add_argument("--vocab", type=Path, help="Path to directory containing ATHENA CSV files")
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=sorted(VOCAB_FILES.values()),
        help="Load only these tables (default: all three)",
    )
    parser.add_argument(
        "--remap",
        action="store_true",
        help="Remap clinical table concept_ids to OMOP standard IDs (run after --vocab)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Run --remap even if it was already run"
    )
    args = parser.parse_args()

    if args.vocab:
        print(f"Loading vocabulary from {args.vocab} ...")
        load_vocab(args.vocab, args.tables)

    if args.remap:
        remap_concept_ids(force=args.force)

    if not args.vocab and not args.remap:
        parser.print_help()
