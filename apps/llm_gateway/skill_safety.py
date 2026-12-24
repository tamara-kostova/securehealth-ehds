"""
Static safety check for synthesized skills.

A skill is Python code written by an external LLM that will later run inside a
Secure Processing Environment. Before it is stored it must pass this check, which
looks only at the source (the code is never executed here).

The check is deliberately strict: a skill is one function that queries the permit's
views through the engine it is given and returns an aggregate. Anything else is refused.
The one exception is a skill written for a step of a supervised question: it may return
patients, and is marked so that nothing but such steps gets it (skills.returns_patients).
"""

import ast
import re

# Modules a skill may import. Everything it needs (engine, pd) is passed in as arguments.
ALLOWED_IMPORTS = {"sqlalchemy", "pandas", "numpy", "math", "datetime", "typing"}

# Builtins that run arbitrary code, reach the filesystem, or escape the function's scope.
FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
}

# DataFrame / connection methods that write data out of the kernel or into the database.
FORBIDDEN_ATTRIBUTES = {
    "to_csv",
    "to_excel",
    "to_json",
    "to_parquet",
    "to_pickle",
    "to_feather",
    "to_hdf",
    "to_sql",
    "to_clipboard",
    "system",
    "popen",
}

_SQL_WRITE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|grant|revoke|truncate|copy|merge)\b",
    re.IGNORECASE,
)
_SQL_SELECT = re.compile(r"\bselect\b", re.IGNORECASE)
_SQL_SELECT_STAR = re.compile(r"\bselect\s+(distinct\s+)?(\w+\.)?\*", re.IGNORECASE)
_SQL_AGGREGATE = re.compile(
    r"\bgroup\s+by\b|\blimit\s+\d+|\b(count|sum|avg|min|max|stddev|variance|percentile_cont)\s*\(",
    re.IGNORECASE,
)


def _string_literals(tree: ast.AST) -> list[str]:
    """Every string in the code, with the constant parts of f-strings joined."""
    out: list[str] = []
    fstring_parts: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    parts.append(value.value)
                    fstring_parts.add(id(value))
                else:
                    parts.append(" ? ")
            out.append("".join(parts))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in fstring_parts
        ):
            out.append(node.value)
    return out


def check_skill_code(code: str, returns_patients: bool = False) -> list[str]:
    """Return the reasons this skill must not be stored. An empty list means it passed.

    A skill marked `returns_patients` need not aggregate, but must name the columns it
    selects. Every other rule holds for it too.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"does not parse: {exc.msg}"]

    problems: list[str] = []

    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1:
        problems.append("must define exactly one top-level function")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # module docstring
        problems.append("only imports and one function are allowed at the top level")
        break

    # getattr is allowed only in its harmless form: a literal, non-underscore attribute
    # name (for example getattr(engine, "dialect", None)). Any other use could reach
    # dunder attributes by a computed name, so it stays forbidden.
    safe_getattr_names: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and not node.args[1].value.startswith("_")
        ):
            safe_getattr_names.add(id(node.func))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if node.level or module not in ALLOWED_IMPORTS:
                problems.append(f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            if id(node) not in safe_getattr_names:
                problems.append(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                problems.append(f"call to '.{node.attr}' is not allowed")
            elif node.attr.startswith("__") and node.attr.endswith("__"):
                problems.append(f"access to '{node.attr}' is not allowed")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            problems.append(f"{type(node).__name__} is not allowed")

    # SQL is often assembled from several strings (a SELECT list here, a GROUP BY there),
    # so aggregation is judged over all of the function's strings together. This is a
    # coarse filter; the run in the SPE, which refuses a result that still carries a
    # person identifier, and the output airlock are the checks that look at real output.
    literals = _string_literals(tree)
    sql_parts = [s for s in literals if _SQL_SELECT.search(s)]
    if any(_SQL_WRITE.search(s) for s in sql_parts):
        problems.append("SQL may only read data")
    if returns_patients:
        if any(_SQL_SELECT_STAR.search(s) for s in sql_parts):
            problems.append("a SELECT must name its columns, not use *")
    elif sql_parts and not _SQL_AGGREGATE.search(" ".join(literals)):
        problems.append("every SELECT must aggregate (GROUP BY or an aggregate) or use LIMIT")

    # Keep the order, drop repeats.
    return list(dict.fromkeys(problems))


def fixed_codes(code: str, question: str) -> list[str]:
    """Numbers of the question (concept codes, years) that are written into the function.

    Such a function answers this one question only. A default value is fine, because a
    caller can replace it, and so is a mention in the docstring.
    """
    tree = ast.parse(code)
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skipped.add(id(node.value))
        if isinstance(node, ast.arguments):
            for default in [*node.defaults, *(d for d in node.kw_defaults if d)]:
                skipped |= {id(n) for n in ast.walk(default)}
    written = {
        number
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and id(node) not in skipped
        for number in re.findall(r"\d{4,}", str(node.value))
    }
    return sorted(written & set(re.findall(r"\d{4,}", question)))


def is_safe_example_call(example: str, name: str) -> bool:
    """True for one short statement that does nothing but call the skill `name`.

    The notebook helper runs the example call by itself to validate a new skill, so it
    may not call anything else.
    """
    if "\n" in example or len(example) > 300:
        return False
    try:
        tree = ast.parse(example)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Assign, ast.Expr)):
        return False
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    return len(calls) == 1 and isinstance(calls[0].func, ast.Name) and calls[0].func.id == name
