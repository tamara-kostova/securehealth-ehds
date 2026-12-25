"""
Skill store: reusable analysis functions that a capable LLM writes for a smaller one.

A skill is one Python function. It is synthesized when the primary LLM cannot produce
working analysis code, either because its reply is unusable or because the code it
wrote failed when the researcher ran it in the SPE.

Life cycle of a skill:

    candidate  -> validated   it ran in an SPE and returned an aggregate
    candidate  -> rejected    it failed when run, or a reviewer refused it
    validated  -> approved    a reviewer read the code and approved it
    any        -> rejected    a reviewer refused it

Only validated or approved skills are offered to later requests (only approved ones
when SKILL_REQUIRE_APPROVAL is set). A stored skill is never overwritten: a new skill
with a taken name is stored under a numbered name.
"""

import ast
import re
from dataclasses import dataclass, field, replace
from datetime import datetime

from sqlalchemy import text

from shared.db import engine

from .embeddings import cosine
from .skill_safety import check_skill_code

# "superseded": a refined version of the skill took its place. The row is kept for the
# audit trail and is never offered again.
STATUSES = ("candidate", "validated", "approved", "rejected", "superseded")


@dataclass
class Skill:
    name: str
    description: str
    code: str
    trigger_keywords: list[str] = field(default_factory=list)
    skill_id: int | None = None
    created_at: datetime | None = None
    use_count: int = 0
    status: str = "candidate"
    source_provider: str = ""
    embedding: list[float] | None = None
    success_count: int = 0
    failure_count: int = 0
    reviewed_by: str | None = None
    # One line showing how to call the function, written with the skill.
    example_call: str = ""
    # A refined skill points at the skill it revises; the revised one points back once
    # the refinement has proved itself and replaced it.
    parent_id: int | None = None
    superseded_by: int | None = None
    # Written for a step of a supervised question, and returns patients. It is offered to
    # such steps only, whose results stay in the SPE until later code aggregates them.
    returns_patients: bool = False


_COLUMNS = (
    "id, name, description, code, trigger_keywords, created_at, use_count, "
    "status, source_provider, embedding, success_count, failure_count, reviewed_by, "
    "example_call, parent_id, superseded_by, returns_patients"
)


def _to_skill(row) -> Skill:
    return Skill(
        skill_id=row.id,
        name=row.name,
        description=row.description,
        code=row.code,
        trigger_keywords=list(row.trigger_keywords or []),
        created_at=row.created_at,
        use_count=row.use_count,
        status=row.status,
        source_provider=row.source_provider or "",
        embedding=list(row.embedding) if row.embedding else None,
        success_count=row.success_count,
        failure_count=row.failure_count,
        reviewed_by=row.reviewed_by,
        example_call=row.example_call or "",
        parent_id=row.parent_id,
        superseded_by=row.superseded_by,
        returns_patients=bool(row.returns_patients),
    )


# The permit view that holds each domain's records (projection.py builds them). One agent
# per domain works with one view.
DOMAIN_VIEWS = {
    "Condition": "conditions",
    "Drug": "drugs",
    "Measurement": "measurements",
    "Visit": "visits",
    "Person": "persons",
}


def view_domain(view: str) -> str | None:
    return next((d for d, v in DOMAIN_VIEWS.items() if v == view), None)


# The columns that every event view has under a name of its own. A skill that takes the view
# and these as arguments works on any of them. `persons` has only the patient column.
_COUNTERPARTS = {
    "Condition": {"concept": "condition_concept_id", "date": "condition_start_date"},
    "Drug": {"concept": "drug_concept_id", "date": "drug_exposure_start_date"},
    "Measurement": {"concept": "measurement_concept_id", "date": "measurement_date"},
    "Visit": {"concept": "visit_concept_id", "date": "visit_start_date"},
    "Person": {},
}
# Columns that only one view has: a skill that needs one belongs to that view.
_ONLY_ONE_VIEW = {"visit_end_date", "gender_concept_id", "year_of_birth"}


def _fixed_words(code: str) -> set[str]:
    """Words in the strings of a function's body. Defaults of its parameters are left
    out, because a caller can replace them, and so are docstrings."""
    tree = ast.parse(code)
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skipped.add(id(node.value))
        if isinstance(node, ast.arguments):
            for default in [*node.defaults, *(d for d in node.kw_defaults if d)]:
                skipped |= {id(n) for n in ast.walk(default)}
    return {
        word
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skipped
        for word in re.findall(r"\w+", node.value.lower())
    }


def for_domain(skill: Skill, domain: str) -> Skill | None:
    """The skill as an agent of `domain` may use it, or None when it does not fit.

    A skill of the domain is returned as it is. A general skill, one that takes its view
    and columns as arguments, fits the other domains too: it comes back with an example
    call that names this domain's view and columns. Concept IDs in the example are left
    alone, since the question supplies them.
    """
    own = skill_domain(skill)
    if own == domain:
        return skill
    if not own or domain not in _COUNTERPARTS:
        return None
    try:
        fixed = _fixed_words(skill.code)
        used = {
            word
            for node in ast.walk(ast.parse(skill.example_call))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            for word in re.findall(r"\w+", node.value.lower())
        }
    except SyntaxError:
        return None
    columns = {c for named in _COUNTERPARTS.values() for c in named.values()} | _ONLY_ONE_VIEW
    if DOMAIN_VIEWS[own] not in used or fixed & (columns | set(DOMAIN_VIEWS.values())):
        return None
    renamed = {DOMAIN_VIEWS[own]: DOMAIN_VIEWS[domain]}
    for column in used & columns:
        kind = next((k for k, name in _COUNTERPARTS[own].items() if name == column), None)
        counterpart = _COUNTERPARTS[domain].get(kind)
        if counterpart is None:
            return None
        renamed[column] = counterpart
    example = skill.example_call
    for old, new in renamed.items():
        example = re.sub(rf"(?<=['\"]){old}(?=['\"])", new, example)
    return replace(skill, example_call=example)


def skill_domain(skill: Skill) -> str:
    """The domain a skill belongs to: the one whose view it reads, or "" if it reads
    several or none can be told.

    Skills usually take the view as an argument, so the example call is what names it.
    The domain is worked out from the code each time and not stored, so it also holds
    for skills written before there were domains.
    """
    found = set()
    for source in (skill.code, skill.example_call):
        try:
            tree = ast.parse(source or "")
        except SyntaxError:
            continue
        descriptions = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in descriptions
            ):
                words = set(re.findall(r"\w+", node.value.lower()))
                found |= {d for d, view in DOMAIN_VIEWS.items() if view in words}
    return found.pop() if len(found) == 1 else ""


def called_functions(text: str, defined: bool = False) -> set[str]:
    """Names of the functions that code calls by name, or with `defined` those it defines.

    `text` may be a model's reply: its fenced blocks are read then.
    """
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    try:
        nodes = list(ast.walk(ast.parse("\n".join(blocks) if blocks else text or "")))
    except SyntaxError:
        return set()
    if defined:
        return {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    return {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def ensure_skills_table() -> None:
    """Create or upgrade the llm_skills table. Non-fatal if the DB is unavailable."""
    try:
        with engine.begin() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS llm_skills (
                    id          SERIAL PRIMARY KEY,
                    name        VARCHAR(200) NOT NULL UNIQUE,
                    description TEXT         NOT NULL,
                    code        TEXT         NOT NULL,
                    trigger_keywords TEXT[]  NOT NULL DEFAULT '{}',
                    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                    use_count   INTEGER      NOT NULL DEFAULT 0
                )
            """))
            # Columns added after the first release. Skills stored before then were
            # reusable straight away, so they keep that standing as 'validated'.
            for ddl in (
                "status VARCHAR(20) NOT NULL DEFAULT 'validated'",
                "source_provider VARCHAR(50) NOT NULL DEFAULT ''",
                "embedding REAL[]",
                "success_count INTEGER NOT NULL DEFAULT 0",
                "failure_count INTEGER NOT NULL DEFAULT 0",
                "reviewed_by VARCHAR(200)",
                "reviewed_at TIMESTAMPTZ",
                "example_call TEXT NOT NULL DEFAULT ''",
                "parent_id INTEGER",
                "superseded_by INTEGER",
                "returns_patients BOOLEAN NOT NULL DEFAULT FALSE",
            ):
                conn.execute(text(f"ALTER TABLE llm_skills ADD COLUMN IF NOT EXISTS {ddl}"))
    except Exception:
        pass


def store_skill(skill: Skill) -> Skill:
    """Insert a new skill and return it with its database id.

    An existing skill is never replaced. If the name is taken, the new skill is stored
    as name_v2, name_v3, and so on. A refined skill is a new row too: it takes the place
    of its parent for reuse through `supersede`, and the parent's row stays.
    """
    base = skill.name
    try:
        with engine.begin() as conn:
            for attempt in range(1, 51):
                name = base if attempt == 1 else f"{base}_v{attempt}"
                row = conn.execute(
                    text("""
                        INSERT INTO llm_skills
                            (name, description, code, trigger_keywords,
                             status, source_provider, embedding, example_call, parent_id,
                             returns_patients)
                        VALUES (:name, :description, :code, :keywords,
                                :status, :source_provider, :embedding, :example_call,
                                :parent_id, :returns_patients)
                        ON CONFLICT (name) DO NOTHING
                        RETURNING id, created_at
                    """),
                    {
                        "name": name,
                        "description": skill.description,
                        "code": skill.code,
                        "keywords": skill.trigger_keywords,
                        "status": skill.status,
                        "source_provider": skill.source_provider,
                        "embedding": skill.embedding,
                        "example_call": skill.example_call,
                        "parent_id": skill.parent_id,
                        "returns_patients": skill.returns_patients,
                    },
                ).fetchone()
                if row:
                    skill.name = name
                    skill.skill_id = row.id
                    skill.created_at = row.created_at
                    break
    except Exception:
        pass
    return skill


def reusable_statuses(require_approval: bool) -> tuple[str, ...]:
    """Statuses a skill must have before it is offered to a later request."""
    return ("approved",) if require_approval else ("validated", "approved")


def _keyword_match(skill_keywords: list[str], words: set[str]) -> tuple[int, float]:
    """(shared words, share of the skill's keyword words found in the query)."""
    kws: set[str] = set()
    for kw in skill_keywords or []:
        kws.update(re.findall(r"\w+", kw.lower()))
    shared = len(kws & words)
    return shared, (shared / len(kws) if kws else 0.0)


# Without embeddings, a skill matches only when the query contains at least two of its
# keyword words and at least 60% of them. One shared word ("patients", "count") is not
# evidence that the skill fits.
MIN_KEYWORD_WORDS = 2
MIN_KEYWORD_COVERAGE = 0.6


def rank_skills(
    skills: list[Skill],
    query: str,
    query_embedding: list[float] | None = None,
    min_similarity: float = 0.85,
    limit: int = 3,
) -> list[Skill]:
    """Order skills by relevance to the query and drop the ones that do not match.

    With a query embedding, a skill that has an embedding is scored by cosine similarity
    and must reach `min_similarity`. A skill without one is matched by its keywords
    (see MIN_KEYWORD_WORDS), so retrieval still works without an embedding provider.
    """
    words = set(re.findall(r"\w+", query.lower()))
    scored: list[tuple[float, float, Skill]] = []
    for skill in skills:
        shared, coverage = _keyword_match(skill.trigger_keywords, words)
        if query_embedding and skill.embedding:
            similarity = cosine(query_embedding, skill.embedding)
            if similarity < min_similarity:
                continue
            # Similarity decides; keyword coverage and past use only break ties.
            scored.append((1.0 + similarity, coverage, skill))
        elif shared >= MIN_KEYWORD_WORDS and coverage >= MIN_KEYWORD_COVERAGE:
            scored.append((coverage, coverage, skill))
    scored.sort(key=lambda s: (s[0], s[1], s[2].use_count), reverse=True)
    return [skill for _, _, skill in scored[:limit]]


def find_matching_skills(
    query: str,
    limit: int = 3,
    statuses: tuple[str, ...] = ("validated", "approved"),
    query_embedding: list[float] | None = None,
    min_similarity: float = 0.85,
    for_step: bool = False,
) -> list[Skill]:
    """Return up to `limit` reusable skills that match the query, best first.

    Skills that return patients are left out unless the query is a step of a supervised
    question (`for_step`).
    """
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text(f"SELECT {_COLUMNS} FROM llm_skills WHERE status = ANY(:statuses)"),
                {"statuses": list(statuses)},
            ).fetchall()
    except Exception:
        return []
    skills = [s for s in map(_to_skill, rows) if for_step or not s.returns_patients]
    return rank_skills(skills, query, query_embedding, min_similarity, limit)


def list_skills(status: str | None = None) -> list[Skill]:
    """All stored skills, newest first, optionally filtered by status."""
    try:
        with engine.connect() as conn:
            if status:
                rows = conn.execute(
                    text(
                        f"SELECT {_COLUMNS} FROM llm_skills WHERE status = :s "
                        "ORDER BY created_at DESC"
                    ),
                    {"s": status},
                ).fetchall()
            else:
                rows = conn.execute(
                    text(f"SELECT {_COLUMNS} FROM llm_skills ORDER BY created_at DESC")
                ).fetchall()
    except Exception:
        return []
    return [_to_skill(r) for r in rows]


def get_skill(skill_id: int) -> Skill | None:
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(f"SELECT {_COLUMNS} FROM llm_skills WHERE id = :id"), {"id": skill_id}
            ).fetchone()
    except Exception:
        return None
    return _to_skill(row) if row else None


def increment_use_count(skill_id: int) -> None:
    try:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE llm_skills SET use_count = use_count + 1 WHERE id = :id"),
                {"id": skill_id},
            )
    except Exception:
        pass


def next_status_after_run(current: str, ok: bool) -> str:
    """Status of a skill after one run in an SPE.

    A candidate is promoted by its first successful run and rejected by a failed one.
    A skill that already proved itself keeps its status: one failure on a different
    question does not undo a validation or a reviewer's approval.
    """
    if current == "candidate":
        return "validated" if ok else "rejected"
    return current


def record_outcome(
    skill_id: int, ok: bool, called: bool = True, returns_patients: bool | None = None
) -> Skill | None:
    """Record that code using this skill ran (ok) or failed in an SPE.

    With `called` false, the code that ran never called the skill: the primary model was
    given it and wrote its own code. That says nothing about the skill, so nothing
    changes, whether the code worked or not.

    `returns_patients` says whether the skill was seen to return patients (None: not
    seen). True always sets the mark. False clears it only for a candidate, at its first
    test, and only if the code also passes the check that every other skill passes. After
    that a report can only narrow who is offered the skill.
    """
    skill = get_skill(skill_id)
    if skill is None or not called:
        return skill
    new_status = next_status_after_run(skill.status, ok)
    marked = skill.returns_patients
    if returns_patients:
        marked = True
    elif returns_patients is False and skill.status == "candidate":
        marked = marked and bool(check_skill_code(skill.code))
    counter = "success_count" if ok else "failure_count"
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"UPDATE llm_skills SET {counter} = {counter} + 1, status = :status, "
                    "returns_patients = :patients WHERE id = :id"
                ),
                {"status": new_status, "id": skill_id, "patients": marked},
            )
    except Exception:
        return None
    promoted = skill.status == "candidate" and new_status == "validated"
    skill.status = new_status
    skill.returns_patients = marked
    if ok:
        skill.success_count += 1
    else:
        skill.failure_count += 1
    # A refinement that has now run successfully replaces the skill it revises. A
    # reviewer's approval is not undone automatically: an approved parent stays until
    # a reviewer approves the refinement.
    if promoted and skill.parent_id is not None:
        parent = get_skill(skill.parent_id)
        if parent is not None and parent.status == "validated":
            supersede(parent.skill_id, skill.skill_id)
    return skill


def supersede(parent_id: int, successor_id: int) -> bool:
    """Retire a skill in favour of its refinement. The row is kept, never deleted."""
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE llm_skills SET status = 'superseded', superseded_by = :successor "
                    "WHERE id = :parent AND status IN ('validated', 'approved')"
                ),
                {"successor": successor_id, "parent": parent_id},
            )
    except Exception:
        return False
    return True


def review_skill(skill_id: int, approve: bool, reviewer: str) -> Skill | None:
    """A reviewer's decision. Only a skill that has run successfully can be approved."""
    skill = get_skill(skill_id)
    if skill is None:
        return None
    if approve and skill.status not in ("validated", "approved"):
        raise ValueError(
            f"Skill is '{skill.status}'; only a skill that ran successfully can be approved"
        )
    new_status = "approved" if approve else "rejected"
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE llm_skills SET status = :status, reviewed_by = :reviewer, "
                    "reviewed_at = NOW() WHERE id = :id"
                ),
                {"status": new_status, "reviewer": reviewer, "id": skill_id},
            )
    except Exception:
        return None
    skill.status = new_status
    skill.reviewed_by = reviewer
    if approve and skill.parent_id is not None:
        supersede(skill.parent_id, skill.skill_id)
    return skill


# ── Failure detection ──────────────────────────────────────────────────────────

_FAILURE_PHRASES = [
    "i don't know",
    "i dont know",
    "i'm not sure how",
    "im not sure how",
    "i cannot generate",
    "i can't generate",
    "i cannot write",
    "i can't write",
    "i'm unable to",
    "im unable to",
    "i do not have enough",
    "i don't have enough",
    "not sure how to",
    "i'm afraid i can't",
    "i'm afraid i cannot",
    "unfortunately, i cannot",
    "unfortunately i cannot",
    "unfortunately, i can't",
    "unfortunately i can't",
]

_INCOMPLETE_CODE_MARKERS = [
    "# your code here",
    "# todo:",
    "# add your",
    "# fill in",
    "# implement this",
    "raise notimplementederror",
    "# ... (rest of",
    "# complete this",
]


def _extract_code_blocks(text: str) -> list[str]:
    """Return the content of all ```python ... ``` fences in the reply."""
    return re.findall(r"```python\s*(.*?)```", text, re.DOTALL)


def _has_syntax_error(reply: str) -> bool:
    """Return True if any fenced code block in the reply fails to compile."""
    for block in _extract_code_blocks(reply):
        try:
            compile(block, "<llm_output>", "exec")
        except SyntaxError:
            return True
    return False


def is_spe_failure(reply: str) -> bool:
    """Return True if the reply signals the LLM could not generate usable code."""
    stripped = reply.strip()
    if len(stripped) < 30:
        return True
    low = stripped.lower()
    if any(phrase in low for phrase in _FAILURE_PHRASES):
        return True
    if any(marker in low for marker in _INCOMPLETE_CODE_MARKERS):
        return True
    if _has_syntax_error(reply):
        return True
    return False
