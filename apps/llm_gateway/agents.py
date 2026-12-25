"""
Domain agents: one agent per data domain, for one step of a supervised question.

An agent starts with a context of its own that holds its domain's view and nothing of
the other domains. It finds skills through the MCP server (skill_mcp.py), limited to its
domain: it lists them, loads the one it wants, and writes code that calls it. Only that
code goes back, and only the shape of its result reaches the supervisor.
"""

import asyncio
import json
from dataclasses import dataclass, field

from mcp import Client

from shared.audit import log_event

from .model_calls import WORKER, call_model
from .providers import get_provider
from .skill_mcp import server
from .skills import Skill, called_functions, view_domain

# Rounds with tools: list, load, and one more load if the first skill does not fit. Small
# models otherwise go on loading skills instead of writing the code.
MAX_ROUNDS = 4
MAX_LOADED = 2

_AGENT_NOTE = """

You are the {domain} agent: you only work with the view `{view}`.
You have a library of tested helper functions for this view, behind two tools:
- list_skills shows what there is. Call it first.
- load_skill loads one of them. Load a function only if its description fits this step.
A loaded function is not a tool. It is a Python function ALREADY DEFINED in the kernel:
call it in your code, passing the pre-loaded `engine` and `pd` objects themselves; do not
define it again and do not copy its body.
Each function says what it returns: an aggregate (counts, averages, small tables) or one row
per patient. Load one only if it returns what this step asks for. If none does, load nothing
and write the code yourself.
When you are done with the tools, reply with one Python code block."""


@dataclass
class AgentReply:
    reply: str
    domain: str
    # Skills the agent loaded, and those of them that its code calls.
    loaded: list[Skill] = field(default_factory=list)
    used: list[Skill] = field(default_factory=list)
    # False when the model server refused the tools, so the agent had no skills.
    tools: bool = True

    def summary(self) -> dict:
        return {
            "domain": self.domain,
            "skills_loaded": [s.name for s in self.loaded],
            "tools": self.tools,
        }


# Arguments of the MCP tools that are not the model's to choose. They are left out of what
# it sees and filled in when a tool is called.
_SET_BY_GATEWAY = ("domain", "for_step")


def _agent_tools(listed) -> list[dict]:
    """The MCP server's tools as the model sees them."""
    tools = []
    for tool in listed:
        schema = dict(tool.input_schema)
        schema["properties"] = {
            k: v for k, v in schema.get("properties", {}).items() if k not in _SET_BY_GATEWAY
        }
        schema["required"] = [k for k in schema.get("required", []) if k not in _SET_BY_GATEWAY]
        tools.append(
            {"name": tool.name, "description": tool.description or "", "input_schema": schema}
        )
    return tools


async def _converse(
    content: str, system: str, domain: str, user_id: str, for_step: bool
) -> AgentReply:
    from openai import BadRequestError

    provider = get_provider()
    messages = [{"role": "user", "content": content}]
    out = AgentReply(reply="", domain=domain)
    failure: Exception | None = None

    async with Client(server) as mcp:
        tools = _agent_tools((await mcp.list_tools()).tools)
        names = {t["name"] for t in tools}
        # An exception that leaves the client's block is wrapped in a group, so it is
        # carried out by hand.
        try:
            done = False
            for round_ in range(MAX_ROUNDS + 1):
                # Without tools the model has to answer.
                offered = None if done or round_ == MAX_ROUNDS else tools
                try:
                    response = call_model(WORKER, provider, messages, offered, system)
                except BadRequestError:
                    if round_ > 0:
                        raise
                    out.tools = False
                    response = call_model(WORKER, provider, messages, None, system)
                    out.reply = response.content
                    break
                if not response.tool_calls or offered is None:
                    out.reply = response.content
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": response.tool_calls,
                    }
                )
                for call in response.tool_calls:
                    log_event(
                        "llm.tool_call",
                        actor=user_id,
                        resource_id=call["name"],
                        details={"input": call["input"], "domain": domain},
                    )
                    known = {s.name for s in out.loaded}
                    if call["name"] in known or call["input"].get("name") in known:
                        # It has what it wants and asks again: time to write the code.
                        done = True
                        text = json.dumps(
                            {"note": "Already loaded. Now write Python code that calls it."}
                        )
                    elif call["name"] in names:
                        arguments = {**call["input"], "domain": domain, "for_step": for_step}
                        result = await mcp.call_tool(call["name"], arguments)
                        text = "".join(getattr(c, "text", "") for c in result.content)
                        if call["name"] == "load_skill" and not result.is_error:
                            _remember(out, json.loads(text))
                    else:
                        text = json.dumps({"error": f"there is no tool {call['name']}"})
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
                done = done or len(out.loaded) >= MAX_LOADED
        except Exception as exc:
            failure = exc
    if failure is not None:
        raise failure

    called = called_functions(out.reply)
    out.used = [s for s in out.loaded if called_functions(s.code, defined=True) & called]
    return out


def _remember(out: AgentReply, data: dict) -> None:
    if "code" not in data or any(s.skill_id == data["skill_id"] for s in out.loaded):
        return
    out.loaded.append(Skill(**data))


def run_domain_agent(
    content: str, view: str, system: str, user_id: str, for_step: bool = False
) -> AgentReply:
    """Let the agent of `view`'s domain answer one step. `content` is all it is told.

    With `for_step` it is also offered the skills that return patients."""
    domain = view_domain(view)
    if domain is None:
        raise ValueError(f"no agent for the view {view!r}")
    note = _AGENT_NOTE.format(domain=domain, view=view)
    return asyncio.run(_converse(content, system + note, domain, user_id, for_step))
