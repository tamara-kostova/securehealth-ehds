"""Domain agents: local model roles, token records, the MCP skill server, the agent loop."""

import asyncio
import importlib
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from sqlalchemy import create_engine, text

from apps.llm_gateway import providers, skill_mcp
from apps.llm_gateway.config import settings
from apps.llm_gateway.main import app
from apps.llm_gateway.model_calls import ContextLimitError, ModelUnavailable, call_model
from apps.llm_gateway.providers import LLMResponse, LocalProvider, local_endpoint
from apps.llm_gateway.skills import DOMAIN_VIEWS, Skill, called_functions, for_domain, skill_domain
from evaluation.skill_eval import check_setup, load_rows, run_arm, summarise
from shared.models import PERMIT_DOMAINS

client = TestClient(app)
FENCE = "`" * 3
SCHEMAS = {
    "conditions": ["pseudo_id", "condition_concept_id"],
    "visits": ["pseudo_id", "visit_concept_id"],
}


def _code(body: str) -> str:
    return f"{FENCE}python\n{body}\n{FENCE}"


def _skill(name: str, view: str, skill_id: int, status: str = "validated") -> Skill:
    return Skill(
        name=name,
        description=f"{name} description",
        code=(
            f"def {name}(engine, pd, view):\n"
            "    return pd.read_sql(f'SELECT COUNT(*) AS n FROM {view}', engine)"
        ),
        skill_id=skill_id,
        status=status,
        example_call=f"result = {name}(engine, pd, '{view}')",
    )


LIBRARY = [
    _skill("count_visits", "visits", 1),
    _skill("count_conditions", "conditions", 2),
    _skill("untested_visits", "visits", 3, status="candidate"),
    Skill(
        name="stress_patients",
        description="stress_patients description",
        code="def stress_patients(engine, pd):\n    return 'SELECT COUNT(*) FROM conditions'",
        skill_id=4,
        status="validated",
        example_call="result = stress_patients(engine, pd)",
    ),
]


# ── Models per role ──────────────────────────────────────────────────────────


@pytest.fixture
def local(monkeypatch):
    def configure(**values):
        for key, value in values.items():
            monkeypatch.setattr(settings, key, value)

    configure(
        local_base_url="http://gpu:8000/v1",
        local_api_key="worker-key",
        local_model="Qwen/Qwen4-35B-A3B",
        local_extra_body={"think": False},
        supervisor_model="",
        supervisor_base_url="",
        supervisor_api_key="",
        supervisor_extra_body={},
        llm_context_limit=None,
    )
    return configure


def test_the_supervisor_is_the_worker_model_unless_it_is_set(local):
    assert local_endpoint(supervisor=True) == local_endpoint()


def test_another_supervisor_model_keeps_the_server_but_not_the_extra_fields(local):
    local(supervisor_model="medgemma2:26b-a4b")
    endpoint = local_endpoint(supervisor=True)
    assert endpoint["model"] == "medgemma2:26b-a4b"
    assert endpoint["api_key"] == "worker-key" and endpoint["extra_body"] == {}


def test_the_workers_key_is_not_sent_to_another_server(local):
    local(supervisor_base_url="http://elsewhere:11434")
    assert local_endpoint(supervisor=True)["api_key"] == ""


def test_ollama_settings_still_work_alone(local):
    local(local_base_url="", local_model="", local_api_key="")
    endpoint = local_endpoint()
    assert endpoint["base_url"] == settings.ollama_base_url
    assert endpoint["model"] == settings.ollama_model


@pytest.mark.parametrize("address", ["http://gpu:8000", "http://gpu:8000/", "http://gpu:8000/v1"])
def test_the_address_may_be_given_with_or_without_v1(local, address):
    local(local_base_url=address)
    assert str(LocalProvider()._client.base_url) == "http://gpu:8000/v1/"


def test_health_names_the_models_but_no_address_or_key(local):
    body = client.get("/health").text
    assert "worker" in body and "gpu:8000" not in body and "worker-key" not in body


# ── Tokens and the context limit ─────────────────────────────────────────────


def _completion(content="ok", prompt=100, completion=20, finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


def _local_provider(*completions) -> LocalProvider:
    provider = LocalProvider()
    provider._client = MagicMock()
    provider._client.chat.completions.create.side_effect = list(completions)
    return provider


def test_a_local_reply_carries_its_tokens_and_loses_its_thinking(local):
    provider = _local_provider(
        _completion("<think>count(1)</think>\nx = 1", finish="length"),
        _completion("<|channel>thought\nhm<channel|>x = 2"),
    )
    first = provider.chat([{"role": "user", "content": "q"}])
    assert first.content == "x = 1"
    assert first.usage == {"cut_off": True, "prompt_tokens": 100, "completion_tokens": 20}
    assert provider.chat([{"role": "user", "content": "q"}]).content == "x = 2"
    sent = provider._client.chat.completions.create.call_args.kwargs
    assert sent["extra_body"] == {"think": False}


def test_json_mode_is_asked_for_one_call_only(local):
    provider = _local_provider(_completion("{}"), _completion())
    call_model("supervisor", provider, [{"role": "user", "content": "q"}], json_reply=True)
    call_model("supervisor", provider, [{"role": "user", "content": "q"}])
    first, second = (c.kwargs for c in provider._client.chat.completions.create.call_args_list)
    assert first["response_format"] == {"type": "json_object"}
    assert "response_format" not in second


def test_a_call_over_the_context_limit_is_refused(local):
    local(llm_context_limit=110)
    with pytest.raises(ContextLimitError):
        _local_provider(_completion()).chat([{"role": "user", "content": "q"}])
    local(llm_context_limit=120)
    assert _local_provider(_completion()).chat([{"role": "user", "content": "q"}]).content == "ok"


def _status_error(cls, status: int, message: str):
    response = httpx.Response(status, request=httpx.Request("POST", "http://gpu"))
    return cls(message, response=response, body=None)


def test_server_errors_are_told_apart():
    provider = MagicMock()
    provider.chat.side_effect = _status_error(
        openai.BadRequestError, 400, "maximum context length is 4096 tokens"
    )
    with pytest.raises(ContextLimitError):
        call_model("worker", provider, [])
    provider.chat.side_effect = _status_error(openai.AuthenticationError, 401, "bad key")
    with pytest.raises(ModelUnavailable):
        call_model("worker", provider, [])
    provider.chat.side_effect = _status_error(openai.BadRequestError, 400, "no tools")
    with pytest.raises(openai.BadRequestError):
        call_model("worker", provider, [])


def test_malformed_tool_arguments_do_not_end_the_request():
    assert providers._tool_arguments('{"name": "x"') == {}
    assert providers._tool_arguments('["x"]') == {}
    assert providers._tool_arguments('{"name": "x"}') == {"name": "x"}


# ── Skill domains ────────────────────────────────────────────────────────────


def test_every_permit_domain_has_an_agent_view():
    assert set(DOMAIN_VIEWS) == set(PERMIT_DOMAINS)


def test_a_skill_belongs_to_the_one_view_it_reads():
    assert skill_domain(LIBRARY[0]) == "Visit"
    both = _skill("join", "visits", 9)
    both.example_call = "result = join(engine, pd, 'visits', 'persons')"
    assert skill_domain(both) == ""
    described = _skill("described", "visits", 9)
    described.code = "def described(engine, pd, v):\n    '''Not for conditions.'''\n    pass"
    assert skill_domain(described) == "Visit"


def _general(example_args: str, body: str = "return pd.read_sql(f'SELECT 1 FROM {view}', engine)"):
    skill = _skill("general", "conditions", 7)
    skill.code = f"def general(engine, pd, view, col='condition_concept_id'):\n    {body}"
    skill.example_call = f"result = general(engine, pd, {example_args})"
    return skill


def test_a_general_skill_fits_other_domains_with_their_names_in_the_example():
    skill = _general("'conditions', \"condition_start_date\", 'condition_concept_id', 40481087")
    assert for_domain(skill, "Condition") is skill
    assert for_domain(skill, "Measurement").example_call == (
        "result = general(engine, pd, 'measurements', \"measurement_date\", "
        "'measurement_concept_id', 40481087)"
    )
    # The stored skill is not changed, and persons has no date or concept to offer.
    assert "'conditions'" in skill.example_call
    assert for_domain(skill, "Person") is None
    assert for_domain(_general("'conditions', 'pseudo_id'"), "Person") is not None


def test_a_skill_tied_to_its_view_stays_in_its_domain():
    fixed_view = _general("'conditions'", "return 'SELECT COUNT(*) FROM conditions'")
    fixed_column = _general("'conditions'", "return f'SELECT condition_concept_id FROM {view}'")
    length_of_stay = _general("'visits', 'visit_start_date', 'visit_end_date'")
    for skill in (fixed_view, fixed_column, length_of_stay):
        assert for_domain(skill, "Drug") is None


def test_called_functions_reads_fenced_code_and_survives_broken_code():
    assert called_functions("Here:\n" + _code("x = count_visits(engine, pd)")) == {"count_visits"}
    assert called_functions(LIBRARY[0].code, defined=True) == {"count_visits"}
    assert called_functions(_code("x = (")) == set()


# ── MCP server ───────────────────────────────────────────────────────────────


def _mcp(tool: str, **arguments):
    async def call():
        async with Client(skill_mcp.server) as mcp:
            result = await mcp.call_tool(tool, arguments)
            return json.loads(result.content[0].text)

    with patch.object(skill_mcp, "list_skills", return_value=LIBRARY):
        return asyncio.run(call())


def test_listing_shows_reusable_skills_of_the_domain_without_code():
    assert _mcp("list_skills", domain="Visit") == [
        {
            "name": "count_visits",
            "description": "count_visits description",
            "returns": "an aggregate",
        },
        # Written for conditions, but it takes the view as an argument.
        {
            "name": "count_conditions",
            "description": "count_conditions description",
            "returns": "an aggregate",
        },
    ]
    assert "error" in _mcp("list_skills", domain="visits; drop")


def test_a_skill_loads_only_within_its_domain_and_only_when_reusable():
    assert _mcp("load_skill", name="count_visits", domain="Visit")["code"] == LIBRARY[0].code
    assert "error" in _mcp("load_skill", name="stress_patients", domain="Visit")
    assert "error" in _mcp("load_skill", name="untested_visits", domain="Visit")


def test_mcp_calls_are_audited():
    with patch.object(skill_mcp, "log_event") as log:
        _mcp("load_skill", name="count_visits", domain="Visit")
    assert log.call_args.args[0] == "llm.mcp_load_skill"


def test_the_library_is_served_over_http_to_local_clients_only():
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "list_skills", "arguments": {"domain": "Visit"}},
    }
    headers = {"Accept": "application/json, text/event-stream"}
    with (
        patch.object(skill_mcp, "list_skills", return_value=LIBRARY),
        patch("apps.llm_gateway.main.ensure_skills_table"),
        TestClient(app, base_url="http://localhost:8006") as running,
    ):
        ok = running.post("/mcp", json=call, headers=headers)
        other = running.post("/mcp", json=call, headers={**headers, "Host": "gateway.example"})
    assert ok.status_code == 200 and "count_visits" in ok.text
    assert other.status_code >= 400


# ── Agent loop ───────────────────────────────────────────────────────────────


def _tool_call(name: str, /, **arguments) -> LLMResponse:
    return LLMResponse("", [{"id": f"id-{name}", "name": name, "input": arguments}])


def _model(*responses):
    model = MagicMock()
    model.model = "worker-model"
    model.chat.side_effect = list(responses)
    return model


def _ask(model, **extra):
    body = {
        "question": "Count the visits",
        "permit_id": "p-1",
        "available_views": list(SCHEMAS),
        "view_schemas": SCHEMAS,
        "intermediate_step": True,
        "agent_view": "visits",
        **extra,
    }
    with (
        patch("apps.llm_gateway.agents.get_provider", return_value=model),
        patch("apps.llm_gateway.main.get_provider", return_value=model),
        patch.object(skill_mcp, "list_skills", return_value=LIBRARY),
        patch("apps.llm_gateway.main.increment_use_count"),
        patch("apps.llm_gateway.main.find_matching_skills") as similarity,
    ):
        response = client.post("/chat/spe", json=body)
    similarity.assert_not_called()
    return response


CALLS_THE_SKILL = LLMResponse(
    _code("step1 = count_visits(engine, pd, 'visits')"),
    usage={"prompt_tokens": 700, "completion_tokens": 30},
)


def test_an_agent_loads_a_skill_of_its_domain_and_returns_code_that_calls_it():
    model = _model(
        _tool_call("list_skills"), _tool_call("load_skill", name="count_visits"), CALLS_THE_SKILL
    )
    data = _ask(model).json()
    assert data["skill_id"] == 1 and data["skill_source"] == "cached"
    assert data["skill_code"] == LIBRARY[0].code
    assert data["agent"] == {"domain": "Visit", "skills_loaded": ["count_visits"], "tools": True}
    assert [c["role"] for c in data["usage"]] == ["worker"] * 3
    assert data["usage"][-1]["prompt_tokens"] == 700


def test_an_agent_sees_its_own_view_and_cannot_choose_a_domain():
    model = _model(_tool_call("load_skill", name="stress_patients", domain="Condition"))
    model.chat.side_effect = [model.chat.side_effect.__next__(), CALLS_THE_SKILL]
    data = _ask(model).json()
    first, second = (c.kwargs for c in model.chat.call_args_list)
    assert "conditions" not in first["messages"][0]["content"]
    assert all("domain" not in t["input_schema"]["properties"] for t in first["tools"])
    assert "No skill with this name" in second["messages"][-1]["content"]
    assert data["agent"]["skills_loaded"] == [] and data["skill_id"] is None


def test_an_agent_that_never_stops_calling_tools_has_to_answer():
    model = MagicMock(model="worker-model")
    model.chat.side_effect = lambda messages, tools, system: (
        _tool_call("list_skills") if tools else CALLS_THE_SKILL
    )
    assert "count_visits" in _ask(model).json()["reply"]


def test_an_agent_that_calls_its_skill_as_a_tool_is_told_to_write_code():
    model = _model(
        _tool_call("load_skill", name="count_visits"), _tool_call("count_visits"), CALLS_THE_SKILL
    )
    assert _ask(model).json()["skill_id"] == 1
    last = model.chat.call_args.kwargs
    assert last["tools"] is None
    assert "write Python code" in last["messages"][-1]["content"]


def test_a_server_without_tool_calling_is_reported():
    model = _model()
    model.chat.side_effect = [
        _status_error(openai.BadRequestError, 400, "tool choice requires a parser"),
        CALLS_THE_SKILL,
    ]
    data = _ask(model).json()
    assert data["agent"]["tools"] is False and "count_visits" in data["reply"]


def test_a_retry_gets_the_skill_its_failed_code_called():
    model = _model(CALLS_THE_SKILL)
    data = _ask(
        model,
        previous_code="step1 = count_visits(engine, pd)",
        execution_error="TypeError: missing argument",
        refine_skills=False,
    ).json()
    assert data["skill_id"] == 1
    assert "count_visits" in model.chat.call_args.kwargs["system"]


def test_an_agent_for_a_view_outside_the_permit_is_refused():
    assert _ask(_model(), agent_view="drugs").status_code == 400


def test_limit_and_outage_come_back_as_such_not_as_code():
    model = MagicMock(model="worker-model")
    model.chat.side_effect = ContextLimitError("too long", {"prompt_tokens": 5000})
    data = _ask(model).json()
    assert data["context_exceeded"] is True and data["reply"] == ""
    assert data["usage"][0]["prompt_tokens"] == 5000
    model.chat.side_effect = _status_error(openai.AuthenticationError, 401, "bad key")
    assert "bad key" in _ask(model).json()["skill_service_error"]


# ── Notebook side ────────────────────────────────────────────────────────────


@pytest.fixture
def spe(monkeypatch):
    os.environ.setdefault("DATABASE_URL", "sqlite://")
    with patch.dict(os.environ, {"DATABASE_URL": "sqlite://"}):
        module = importlib.import_module("spe_startup")
    monkeypatch.setattr(module, "engine", create_engine("sqlite://", future=True))
    monkeypatch.setattr(module, "available_views", list(SCHEMAS))
    monkeypatch.setattr(module, "view_schemas", SCHEMAS)
    return module


def _post(replies: list, calls: list):
    def post(url, json=None, timeout=None):
        calls.append((url.rsplit("8006", 1)[-1], json))
        return MagicMock(ok=True, json=lambda: replies.pop(0))

    return post


def _usage(role, n):
    return [
        {
            "role": role,
            "prompt_tokens": n,
            "completion_tokens": 1,
            "context_exceeded": False,
            "cut_off": False,
        }
    ]


PLAN = {
    "steps": [
        {"name": "step1", "view": "conditions", "task": "a"},
        {"name": "step2", "view": "visits", "task": "b"},
    ],
    "usage": _usage("supervisor", 10),
}


def test_each_step_goes_to_its_views_agent_and_the_cost_adds_up(spe):
    agent = {"domain": "Condition", "skills_loaded": [], "tools": True}
    replies = [
        PLAN,
        {"reply": _code("step1 = 1"), "usage": _usage("worker", 20), "agent": agent},
        {"reply": _code("step2 = 2"), "usage": _usage("worker", 30), "agent": agent},
        {"reply": _code("result = step1 + step2"), "usage": _usage("supervisor", 40)},
    ]
    calls, ns = [], {"engine": spe.engine, "pd": pd, "text": text}
    with patch.object(spe.requests, "post", side_effect=_post(replies, calls)):
        result = spe.run_assistant("q", namespace=ns, supervise=True)
    assert ns["result"] == 3
    assert [b.get("agent_view") for u, b in calls if u == "/chat/spe"] == ["conditions", "visits"]
    assert [c["prompt_tokens"] for c in result["usage"]] == [10, 20, 30, 40]
    assert len(result["supervisor"]["agents"]) == 2


def test_only_the_accepted_code_counts_as_the_answer(spe):
    refused = "wrong = 330\nprint(wrong)\nraise ValueError('x')"
    replies = [{"reply": _code(refused)}, {"reply": _code("result = 0\nprint(result)")}]
    ns = {"engine": spe.engine, "pd": pd}
    with patch.object(spe.requests, "post", side_effect=_post(replies, [])):
        result = spe.run_assistant("q", namespace=ns)
    assert result["printed"] == "0\n" and result["answer_names"] == ["result"]


def test_a_reply_without_code_is_a_failure(spe):
    replies = [{"reply": ""}, {"reply": ""}]
    with patch.object(spe.requests, "post", side_effect=_post(replies, [])):
        result = spe.run_assistant("q", namespace={"engine": spe.engine, "pd": pd})
    assert result["ok"] is False and "no code" in result["error"]


def test_a_context_overflow_is_not_retried(spe):
    calls = []
    replies = [{"reply": "", "context_exceeded": True, "usage": _usage("worker", 9)}]
    with patch.object(spe.requests, "post", side_effect=_post(replies, calls)):
        result = spe.run_assistant("q", namespace={"engine": spe.engine, "pd": pd})
    assert result["ok"] is False and result["context_exceeded"] and len(calls) == 1
    assert result["usage"][0]["prompt_tokens"] == 9


# ── Evaluation ───────────────────────────────────────────────────────────────


def test_the_cost_of_an_answer_is_in_the_rows_and_the_summary(tmp_path):
    answer = {
        "ok": True,
        "attempts": 2,
        "usage": _usage("worker", 500) + _usage("worker", 900) + _usage("supervisor", 700),
        "supervisor": {
            "steps": 2,
            "steps_with_skill": 1,
            "fallback": None,
            "agents": [{"domain": "Visit", "skills_loaded": ["a"], "tools": True}],
        },
    }
    path = tmp_path / "rows.csv"
    questions = [{"id": "q1", "role": "heldout", "question": "a"}]
    run_arm("supervised_mcp", questions, lambda q, s: answer, rows_path=path)
    entry = summarise(load_rows(path))["arms"]["supervised_mcp"]
    assert entry["cost"]["largest_worker_call"] == 901
    assert entry["cost"]["largest_supervisor_call"] == 701
    assert entry["cost"]["mean_tokens"] == 2103
    assert entry["supervisor"]["skills_loaded"] == 1


def test_a_run_is_not_resumed_with_other_models(tmp_path):
    check_setup(tmp_path, {"worker": "a"})
    check_setup(tmp_path, {"worker": "a"})
    with pytest.raises(SystemExit):
        check_setup(tmp_path, {"worker": "b"})
