"""
MCP server for the skill library: agents look skills up when they need them.

    list_skills(domain)        names and one-line descriptions, nothing else
    load_skill(name, domain)   one skill's code and an example call

A prompt therefore holds only the skills an agent asked for, however large the library
grows. The server returns skill code, never data, and only skills that may be reused
(see skills.reusable_statuses). Every call is written to the audit log.

A skill that takes its view as an argument is general: it is listed for every domain whose
view has the columns it needs, with the example call rewritten for that view.

A skill that returns patients is served only with `for_step`, which the gateway sets for an
agent that works on a step of a supervised question. Other clients get aggregates only.

The gateway's own agents connect to it in-process (agents.py). It is also served at
/mcp on the gateway's port for other MCP clients on the same machine.
"""

import json

from mcp.server import MCPServer

from shared.audit import log_event

from .config import settings
from .skills import (
    DOMAIN_VIEWS,
    Skill,
    for_domain,
    list_skills,
    reusable_statuses,
    skill_domain,
)

server = MCPServer(
    "securehealth-skills",
    instructions="Tested analysis helpers for permit views, grouped by data domain.",
    log_level="WARNING",
)


def reusable_in(domain: str, for_step: bool = False) -> list[Skill]:
    """The skills an agent of this domain may reuse: its own first, then general ones that
    were written for another view but take the view as an argument (skills.for_domain).
    Those that return patients are for steps only."""
    statuses = reusable_statuses(settings.skill_require_approval)
    stored = [
        s for s in list_skills() if s.status in statuses and (for_step or not s.returns_patients)
    ]
    stored.sort(key=lambda s: (skill_domain(s) != domain, -s.use_count, s.name))
    fitting = [for_domain(s, domain) for s in stored]
    return [s for s in fitting if s is not None]


def _returns(skill: Skill) -> str:
    return "one row per patient" if skill.returns_patients else "an aggregate"


def _unknown_domain(domain: str) -> str | None:
    if domain in DOMAIN_VIEWS:
        return None
    return json.dumps({"error": f"domain must be one of {', '.join(DOMAIN_VIEWS)}"})


@server.tool(name="list_skills")
def list_skills_tool(domain: str, for_step: bool = False) -> str:
    """List the tested helper functions for this data domain: name, what each one does and
    what it returns (an aggregate, or one row per patient)."""
    problem = _unknown_domain(domain)
    if problem:
        return problem
    skills = reusable_in(domain, for_step)
    log_event(
        "llm.mcp_list_skills",
        actor="mcp",
        resource_id=domain,
        details={"skills": len(skills)},
    )
    return json.dumps(
        [{"name": s.name, "description": s.description, "returns": _returns(s)} for s in skills]
    )


@server.tool(name="load_skill")
def load_skill_tool(name: str, domain: str, for_step: bool = False) -> str:
    """Load one helper function by its name from list_skills: its code and an example call."""
    problem = _unknown_domain(domain)
    if problem:
        return problem
    skill = next((s for s in reusable_in(domain, for_step) if s.name == name), None)
    log_event(
        "llm.mcp_load_skill",
        actor="mcp",
        resource_id=domain,
        details={"skill": name[:200], "found": skill is not None},
    )
    if skill is None:
        return json.dumps({"error": "No skill with this name. Use a name from list_skills."})
    return json.dumps(
        {
            "skill_id": skill.skill_id,
            "name": skill.name,
            "description": skill.description,
            "code": skill.code,
            "example_call": skill.example_call,
            "returns_patients": skill.returns_patients,
        }
    )
