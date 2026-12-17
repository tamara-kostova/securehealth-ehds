"""
Remove data values from an error message before it leaves the SPE's trust boundary.

When generated code fails in the SPE, the notebook helper sends the error text to the
gateway, which passes it to the primary LLM and, for skill synthesis and refinement, to
an external model. An error can quote the data it choked on ("could not convert string
to float: 'Viral sinusitis'", "Key (pseudo_id)=(3fa9...) already exists"), so the text is
scrubbed first.

The rule is an allowlist: a quoted string, a number or a value echoed by a known
message pattern is kept only if it is made of words that were already outside the SPE
(the question, the code the model wrote, the view and column names, stored skill code)
or of Python type names. Everything else becomes a placeholder. The exception type and
the wording of the message are kept, because that is what the model needs to fix the
code.

This is pattern-based: a value that an error prints without quotes, in a message this
module does not know, passes through. `scrub_error` is the only entry point.
"""

import builtins
import re

MAX_LENGTH = 500

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A quote that opens after a word character is an apostrophe ("doesn't"), not a string.
_QUOTED = re.compile(r"""(?<!\w)(['"])((?:(?!\1)[^\n]){0,300})\1""")
# Any token that contains a digit, including decimals such as 68.5.
_NUMERIC = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9_]*\d[A-Za-z0-9_]*(?:\.\d+)?")
_POSITIONAL = re.compile(r"(?:line|LINE|position|character|argument|arguments)\s*$")
_DTYPE = re.compile(
    r"^(?:u?int|float|complex|datetime|timedelta|bool|str|bytes|utf|base)_?\d+$|^[A-Z]\d+$"
)
_LINK = re.compile(r"\(Background on this error at: [^)]*\)")

# Messages that print the offending value without quotes: the group is the value.
_ECHOES = [
    re.compile(r"(unable to parse: )([^\n]+?)(, at position|\n|$)"),
    re.compile(r"(could not convert string to \w+: )([^\n]+?)(\n|$)"),
    re.compile(r"(invalid literal for \w+\(\) with base \d+: )([^\n]+?)(\n|$)"),
    re.compile(r"(Unknown string format: )([^\n]+?)(\n|$)"),
    re.compile(r"(time data )(.+?)( does not match| doesn't match)"),
    re.compile(r"(invalid input syntax for type [\w ]+: )([^\n]+?)(\n|$)"),
    re.compile(r"(DETAIL:\s+)([^\n]+?)(\n|$)"),
]

# Names of types and libraries that errors mention and that carry no data.
_VOCABULARY = {name.lower() for name in dir(builtins)} | {
    "series",
    "dataframe",
    "index",
    "multiindex",
    "rangeindex",
    "datetimeindex",
    "timedeltaindex",
    "periodindex",
    "categoricalindex",
    "timestamp",
    "timedelta",
    "period",
    "nat",
    "nan",
    "nonetype",
    "ellipsis",
    "function",
    "method",
    "module",
    "generator",
    "datetime",
    "date",
    "time",
    "decimal",
    "ndarray",
    "numpy",
    "pandas",
    "sqlalchemy",
    "psycopg2",
    "engine",
    "connection",
    "cursorresult",
    "row",
    "textclause",
    "comparator",
    "groupby",
    "dataframegroupby",
    "seriesgroupby",
    "class",
    "column",
    "not",
    "found",
    "ns",
    "us",
    "ms",
    "utc",
}


def known_words(*texts: str | None) -> set[str]:
    """The words of texts that are already outside the SPE, lower-cased."""
    words: set[str] = set()
    for text in texts:
        if text:
            words.update(w.lower() for w in re.findall(r"[A-Za-z0-9_]+", text))
    return words


def _is_known(content: str, known: set[str]) -> bool:
    """Whether a quoted or echoed value consists only of words seen outside the SPE."""
    tokens = re.findall(r"[A-Za-z0-9_]+", content)
    if not tokens:
        return True  # punctuation only, such as '<' or ''
    return all(t.lower() in known or t.lower() in _VOCABULARY for t in tokens)


def scrub_error(error: str | None, known: set[str] | None = None) -> str | None:
    """`error` with data values replaced by placeholders. See the module docstring."""
    if not error:
        return error
    known = known or set()
    text = _LINK.sub("", error)

    def _echo(match: re.Match) -> str:
        value = match.group(2)
        kept = value if _is_known(value, known) else "<value>"
        return match.group(1) + kept + match.group(3)

    for pattern in _ECHOES:
        text = pattern.sub(_echo, text)

    def _quoted(match: re.Match) -> str:
        quote, content = match.group(1), match.group(2)
        return match.group(0) if _is_known(content, known) else f"{quote}<value>{quote}"

    text = _QUOTED.sub(_quoted, text)

    def _numeric(match: re.Match) -> str:
        token = match.group(0)
        if len(token) == 1 or token.lower() in known or _DTYPE.match(token):
            return token
        if _WORD.fullmatch(token) and token.lower() in _VOCABULARY:
            return token
        if _POSITIONAL.search(text[: match.start()]):
            return token
        return "<number>" if re.fullmatch(r"[\d.]+", token) else "<value>"

    text = _NUMERIC.sub(_numeric, text)
    return text.strip()[:MAX_LENGTH]
