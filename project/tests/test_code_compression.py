"""Syntax and prompt-context regressions for CSC-17."""

import ast
import io
import subprocess
import sys
import time
import tokenize
from pathlib import Path

import pytest
from tree_sitter import Language, Parser
import tree_sitter_javascript

from compressor.code import compress_code_blocks


def fenced(source, language="python"):
    return f"```{language}\n{source}```\n"


def contents(prompt):
    return prompt.split("\n", 1)[1].rsplit("```", 1)[0]


def payload(source):
    return [
        (item.type, item.string)
        for item in tokenize.generate_tokens(io.StringIO(source).readline)
        if item.type in {tokenize.STRING, tokenize.COMMENT}
    ]


def test_python_compacts_layout_and_preserves_runtime_and_prompt_context():
    source = '''\n# prices are in cents
def price(value):
    """Return cents, not dollars.  Keep this contract."""

    if value < 0:
        raise ValueError("not valid  // #")
    return (
        value + 100
    )
'''
    compressed = contents(compress_code_blocks(fenced(source)))
    assert len(compressed) < len(source)
    assert ast.dump(ast.parse(compressed)) == ast.dump(ast.parse(source))
    assert payload(compressed) == payload(source)
    namespace = {}
    exec(compressed, namespace)
    assert namespace["price"](125) == 225
    assert namespace["price"].__doc__ == "Return cents, not dollars.  Keep this contract."
    with pytest.raises(ValueError, match="not valid"):
        namespace["price"](-1)


def test_python_preserves_multiline_string_bytes_and_type_directives():
    source = '''def example():
    # preserve units, noqa, and tool directives
    text = """first
        indented   text
    last"""
    value = 1  # type: int
    return text, value
'''
    compressed = contents(compress_code_blocks(fenced(source, "py")))
    assert payload(compressed) == payload(source)
    assert ast.dump(ast.parse(compressed, type_comments=True)) == ast.dump(ast.parse(source, type_comments=True))


@pytest.mark.parametrize(("source", "expected"), [
    # an own-line comment stays above the argument it describes
    ("limits = dict(\n    timeout=30,\n    # must stay below 5, or the API bans the key\n    retries=3,\n)\n",
     "limits =dict (\ntimeout =30 ,\n# must stay below 5, or the API bans the key\nretries =3 ,\n)\n"),
    ('RATE_LIMITS = {\n    "free": 10,\n    # enterprise customers have no limit\n    "enterprise": None,\n}\n',
     'RATE_LIMITS ={\n"free":10 ,\n# enterprise customers have no limit\n"enterprise":None ,\n}\n'),
    # a trailing comment stays with the code on its own line only
    ("def connect(\n    host,\n    # seconds; 0 disables the timeout\n    timeout=10,\n    retries=3,  # per host\n):\n"
     "    pass\n",
     "def connect (\nhost ,\n# seconds; 0 disables the timeout\ntimeout =10 ,\nretries =3 ,# per host\n):\n pass \n"),
    ("total = price + \\\n    tax  # tax is already included\n",
     "total =price +\\\ntax # tax is already included\n"),
    # a statement without a comment of its own is still joined
    ("# no comment inside\nvalues = [\n    1,\n    2,\n]\nlimits = dict(\n    timeout=30,  # seconds\n"
     "    retries=3,\n)\n",
     "# no comment inside\nvalues =[1 ,2 ,]\nlimits =dict (\ntimeout =30 ,# seconds\nretries =3 ,\n)\n"),
], ids=["arguments", "entries", "signature", "backslash", "uncommented"])
def test_python_comments_keep_the_lines_they_describe(source, expected):
    assert contents(compress_code_blocks(fenced(source))) == expected


@pytest.mark.parametrize(("source", "expected"), [
    # tokenize puts a comment line before the DEDENT or INDENT of the next line
    ("def handler(event):\n    if event.retry:\n        backoff()\n    # every request, retried or not, is audited\n"
     "    audit(event)\n",
     "def handler (event ):\n if event .retry :\n  backoff ()\n # every request, retried or not, is audited\n"
     " audit (event )\n"),
    ("class Cache:\n    def get(self, key):\n        return self.data[key]\n\n"
     "# NOTE: everything below runs at import time\ncache = Cache()\n",
     "class Cache :\n def get (self ,key ):\n  return self .data [key ]\n"
     "# NOTE: everything below runs at import time\ncache =Cache ()\n"),
    ("def total(items):\n    # items may be empty\n    return sum(items)\n",
     "def total (items ):\n # items may be empty\n return sum (items )\n"),
    ("if ready:\n    start()\n    # still part of the if\nstop()\n",
     "if ready :\n start ()\n # still part of the if\nstop ()\n"),
    # a comment indented between two blocks belongs to the outer one
    ("def f():\n    x = 1\n#    y = 2\n    return x\n", "def f ():\n x =1 \n#    y = 2\n return x \n"),
    ("TIMEOUT = 30  # seconds, applies to\n              # every request\nRETRIES = 3\n",
     "TIMEOUT =30 # seconds, applies to\n# every request\nRETRIES =3 \n"),
    ("if ready:\n    if retry:\n        wait()\n      # half indented\n    go()\n",
     "if ready :\n if retry :\n  wait ()\n # half indented\n go ()\n"),
], ids=["dedent", "module", "indent", "end-of-block", "column-0", "aligned", "between"])
def test_python_comment_lines_keep_their_block(source, expected):
    assert contents(compress_code_blocks(fenced(source))) == expected


SINCE_3_12 = pytest.mark.skipif(sys.version_info < (3, 12), reason="f-string syntax new in Python 3.12")
SINCE_3_14 = pytest.mark.skipif(sys.version_info < (3, 14), reason="t-strings are new in Python 3.14")


# Python 3.12 and later tokenize the parts of an f-string (PEP 701), and 3.14 those of a t-string
@pytest.mark.parametrize(("source", "expected"), [
    ('def label(user):\n    return f"{user.name} <{user.email}>"\n',
     'def label (user ):\n return f"{user.name} <{user.email}>"\n'),
    ('def g():\n    return f"""{\n        a\n        +\n        b\n    }"""\n',
     'def g ():\n return f"""{\n        a\n        +\n        b\n    }"""\n'),
    ('def g():\n    if a:\n        return f"{x}" \\\n            f"{y}"\n', 'def g ():\n if a :\n  return f"{x}" f"{y}"\n'),
    ('def g():\n    return f"{a}" "b"\n', 'def g ():\n return f"{a}" "b"\n'),
    ('def g():\n    return "b" f"{a}"\n', 'def g ():\n return "b" f"{a}"\n'),
    pytest.param('def g():\n    return f"""{\n        a  # comment\n        + b\n    }"""\n',
                 'def g ():\n return f"""{\n        a  # comment\n        + b\n    }"""\n', marks=SINCE_3_12),
    pytest.param('def g():\n    return f"{f"{a}"}"\n', 'def g ():\n return f"{f"{a}"}"\n', marks=SINCE_3_12),
    pytest.param('def g():\n    return t"{a} {b!r}"\n', 'def g ():\n return t"{a} {b!r}"\n', marks=SINCE_3_14),
], ids=["fields", "multiline", "continued", "then-plain", "plain-then", "comment", "nested", "template"])
def test_python_keeps_f_strings_as_written(source, expected):
    assert contents(compress_code_blocks(fenced(source))) == expected


@pytest.mark.parametrize("directive", [
    "# pylint: disable=unused-variable", "# noqa: F841", "# fmt: off",
    "# type: ignore[assignment]", "# isort: skip", "# pyright: strict",
    "# ruff: noqa", "# coding: utf-8", "#!/usr/bin/env python3",
])
def test_python_tool_directives_keep_original_indentation_and_lines(directive):
    source = f"def example():\n    {directive}\n    value = 42\n    return value\n"
    prompt = fenced(source)
    assert compress_code_blocks(prompt) == prompt


@pytest.mark.parametrize(("language", "source"), [
    # each would be compacted if it didn't use source reflection
    ("python", "import inspect\n\ndef example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(inspect.getsource(example))\n"),
    ("python", "def example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(example.__code__.co_firstlineno)\n"),
    # the same in f-strings, which Python 3.10 and 3.11 return as one token
    ("python", "import inspect\n\ndef example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(f'{inspect.getsource(example)}')\n"),
    ("python", "def example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(f'line {example.__code__.co_firstlineno}')\n"),
    # and in an f-string nested in one, or in a format spec, which is an f-string in the AST
    ("python", "import inspect\n\ndef example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(f\"{f'{inspect.getsource(example)}'}\")\n"),
    ("python", "import inspect\n\ndef example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(f'{example():{len(inspect.getsource(example))}}')\n"),
    # with an alias, getsource is only in the import, which the AST check doesn't read
    ("python", "from inspect import getsource as gs\n\ndef example():\n    return 42\n\nif __name__ == '__main__':\n"
               "    print(gs(example))\n"),
    ("js", "function example( ) {\n    return 42;\n}\nconsole.log(example.toString());\n"),
    ("js", "function example( ) {\n    return 42;\n}\nFunction.prototype.toString.call(example);\n"),
])
def test_known_source_reflection_passes_through(language, source):
    prompt = fenced(source, language)
    assert compress_code_blocks(prompt) == prompt


@pytest.mark.parametrize("quotes", [
    ("'", '"', "'''", '"""'),  # as deep as Python 3.10 and 3.11 allow
    pytest.param(('"',) * 20, marks=SINCE_3_12),
], ids=["quote-kinds", "same-quotes"])
def test_python_reflection_check_reads_each_node_once(monkeypatch, quotes):
    # Python 3.12 and later allow f-strings nested about 150 deep (PEP 701), so
    # reading each again for every f-string around it made such a block slow
    text = "[" + ", ".join(["item"] * 20) + "]"
    for quote in quotes:
        text = f"f{quote}{{{text}}}{quote}"
    source = f"def items(item):\n\n    return {text}\n"
    nodes = sum(1 for _ in ast.walk(ast.parse(source)))
    read = []

    def children(node, real=ast.iter_child_nodes):
        read.append(node)
        return real(node)

    with monkeypatch.context() as patch:
        # ast.walk gets each node's children from iter_child_nodes
        patch.setattr(ast, "iter_child_nodes", children)
        compressed = contents(compress_code_blocks(fenced(source)))
    assert compressed == f"def items (item ):\n return {text}\n"
    # twice to tell how long compiling takes, once in the reflection check
    assert len(read) == 3 * nodes


@pytest.mark.parametrize("source", [
    "def broken(:\n    pass\n",
    "return 42\n",
    "text = '''unfinished\n",
    "if True:\n  a = 1\n b = 2\n",
])
def test_invalid_python_passes_through(source):
    prompt = fenced(source)
    assert compress_code_blocks(prompt) == prompt


@pytest.mark.parametrize("source", [
    "x = " + "-" * 7000 + "1\n",
    "x = " + "not " * 20000 + "True\n",
    "f = " + "lambda: " * 20000 + "0\n",
], ids=["unary-minus", "not", "lambda"])
def test_too_deeply_nested_python_passes_through(source):
    # Python's parser raises MemoryError, not SyntaxError, for these
    prompt = fenced(source)
    assert compress_code_blocks(prompt) == prompt


def test_python_does_not_execute_prompt_code(tmp_path):
    destination = tmp_path / "must-not-exist"
    source = f"from pathlib import Path\n\nPath({str(destination)!r}).write_text('oops')\n"
    compress_code_blocks(fenced(source))
    assert not destination.exists()


def javascript_tree(source):
    parser = Parser(Language(tree_sitter_javascript.language()))
    tree = parser.parse(source.encode())
    assert not tree.root_node.has_error
    return str(tree.root_node)


def test_javascript_compacts_modern_syntax_without_losing_comments_or_literals():
    source = '''"use strict";

// timeout is in milliseconds
function config( value ) {
    const pattern = /https?:\\/\\/[^ ]+/g;
    const text = `line one
        literal indentation ${value}`;
    return { timeout: value?.timeout ?? 1000, pattern, text };
}
'''
    compressed = contents(compress_code_blocks(fenced(source, "javascript")))
    assert len(compressed) < len(source)
    assert javascript_tree(compressed) == javascript_tree(source)
    assert '"use strict";' in compressed
    assert "// timeout is in milliseconds\n" in compressed
    assert "/https?:\\/\\/[^ ]+/g" in compressed
    assert "`line one\n        literal indentation ${value}`" in compressed


@pytest.mark.parametrize("source", [
    "function f() {\n    return\n        { answer: 42 };\n}\n",
    "let x = 1;\n\nlet y = 2;\nx\n    ++y;\n",
    "const result = 1 + // preserve the next line\n    2;\n",
    "const f = async\n    () => 1;\n",  # invalid restricted newline is left alone
    "function broken( {\n",
    "const url = 'http://example.com/a  b';\n\n",
    "const text = String.raw`two  spaces\\n`;\n\n",
    "#!/usr/bin/env node\n\nconst value = 42;\n",
    "export const answer = 1_000n;\n\n",
])
def test_javascript_retains_asi_boundaries_and_fails_open(source):
    prompt = fenced(source, "js")
    compressed = contents(compress_code_blocks(prompt))
    parser = Parser(Language(tree_sitter_javascript.language()))
    if parser.parse(source.encode()).root_node.has_error:
        assert compressed == source
    else:
        assert javascript_tree(compressed) == javascript_tree(source)
    assert len(compressed) <= len(source)


@pytest.mark.parametrize("source", [
    "function load( ) {\n    const data = await   fetch( url );\n    return data;\n}\n",
    "while (ready) {}\nbreak;\n\n",
    "let  x = 1;\nlet  x = 2;\n",
], ids=["await", "break", "duplicate-let"])
def test_javascript_errors_only_an_engine_reports_are_compacted(source):
    # Unlike Python, which must compile, JavaScript is checked by Tree-sitter's grammar only
    compressed = contents(compress_code_blocks(fenced(source, "js")))
    assert len(compressed) < len(source)
    assert javascript_tree(compressed) == javascript_tree(source)


# Tree-sitter's error recovery is slow on some invalid code: unbounded, this
# 80 KB block took about 7 s to parse, and 250 KB of it 80 s
SLOW_JAVASCRIPT = fenced("x = " + "#@%" * 27_000 + "\n", "js")
VALID_JAVASCRIPT = fenced("function f( ) {\n    return 42;\n}\n", "js")


def test_javascript_that_parses_too_slowly_passes_through():
    start = time.perf_counter()
    result = compress_code_blocks(SLOW_JAVASCRIPT)
    seconds = time.perf_counter() - start
    assert result == SLOW_JAVASCRIPT
    assert seconds < 3


def test_javascript_blocks_of_a_prompt_share_the_parse_time():
    # The first slow block uses up the time, so the blocks after it aren't parsed
    prompt = VALID_JAVASCRIPT + SLOW_JAVASCRIPT * 3 + VALID_JAVASCRIPT
    expected = compress_code_blocks(VALID_JAVASCRIPT) + SLOW_JAVASCRIPT * 3 + VALID_JAVASCRIPT
    start = time.perf_counter()
    result = compress_code_blocks(prompt)
    seconds = time.perf_counter() - start
    assert result == expected
    assert seconds < 3


def test_javascript_after_quickly_rejected_code_is_still_compacted():
    broken = fenced("function broken( {\n", "js")
    assert compress_code_blocks(broken * 3 + VALID_JAVASCRIPT) == broken * 3 + compress_code_blocks(VALID_JAVASCRIPT)


class Clocks:
    """The time module as compressor.code sees it, with clocks a test sets.

    Each reading finds wall-clock time wall_step further on and this thread's
    CPU time cpu_step further on, as when other requests run in between.
    """

    def __init__(self, wall_step, cpu_step):
        self.wall = self.cpu = 0.0
        self.wall_step, self.cpu_step = wall_step, cpu_step

    def perf_counter(self):
        self.wall += self.wall_step
        return self.wall

    def thread_time(self):
        self.cpu += self.cpu_step
        return self.cpu


def test_javascript_parse_time_counts_only_this_threads_cpu_time(monkeypatch):
    # Another request can run between the clock readings around a parse, here
    # for a second each time, and that time isn't this text's
    expected = compress_code_blocks(VALID_JAVASCRIPT) * 3
    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=1.0, cpu_step=0.001))
    assert compress_code_blocks(VALID_JAVASCRIPT * 3) == expected


def test_javascript_parse_time_is_used_up_by_this_threads_cpu_time(monkeypatch):
    # Each parse takes 0.3 s of CPU time: the first block's two parses use up
    # the 0.5 s, so the other blocks aren't parsed
    expected = compress_code_blocks(VALID_JAVASCRIPT) + VALID_JAVASCRIPT * 2
    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=0.0, cpu_step=0.3))
    assert compress_code_blocks(VALID_JAVASCRIPT * 3) == expected


def _parse_fails():
    raise ValueError("Parsing failed")  # what py-tree-sitter 0.25.2 does when a parse times out


@pytest.mark.parametrize("timed_out", [_parse_fails, lambda: None], ids=["raises", "returns-none"])
def test_a_javascript_parse_that_times_out_uses_up_the_parse_time(monkeypatch, timed_out):
    # Tree-sitter's timeout is wall-clock time, so a parse can run out of time
    # having had little CPU time, when the OS runs something else meanwhile
    timeouts = []

    class FirstParseTimesOut:
        def __init__(self, language):
            self.parser = Parser(language)

        def parse(self, data):
            timeouts.append(self.timeout_micros)
            return timed_out() if len(timeouts) == 1 else self.parser.parse(data)

    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=0.0, cpu_step=0.001))
    monkeypatch.setattr("compressor.code.Parser", FirstParseTimesOut)
    assert compress_code_blocks(VALID_JAVASCRIPT * 3) == VALID_JAVASCRIPT * 3
    assert timeouts == [500_000]


def test_valid_javascript_up_to_the_size_cap_is_still_compacted():
    source = ("function total( items ) {\n    let sum = 0;\n    for (const item of items) {\n        sum += item;\n"
              "    }\n    return sum;\n}\n") * 2000
    assert 200_000 < len(source.encode()) < 256_000
    compressed = contents(compress_code_blocks(fenced(source, "js")))
    assert len(compressed) < len(source)
    assert javascript_tree(compressed) == javascript_tree(source)


def test_python_after_javascript_that_used_up_the_parse_time_is_still_compacted():
    python = fenced("def f():\n\n    return 42\n")
    assert compress_code_blocks(python) != python
    assert compress_code_blocks(SLOW_JAVASCRIPT + python) == SLOW_JAVASCRIPT + compress_code_blocks(python)


def test_javascript_after_python_slower_than_the_parse_time_is_still_compacted(monkeypatch):
    # Compacting this Python takes longer than all the parse time, which only
    # parsing JavaScript uses up
    monkeypatch.setattr("compressor.code._JS_PARSE_SECONDS", 0.05)
    python = fenced("".join(f"def f{number}():\n\n    return {number}\n\n\n" for number in range(2000)))
    compacted = compress_code_blocks(VALID_JAVASCRIPT)
    assert compacted != VALID_JAVASCRIPT
    assert compress_code_blocks(python + VALID_JAVASCRIPT) == compress_code_blocks(python) + compacted


VALID_PYTHON = fenced("def f():\n\n    return 42\n")


def test_python_blocks_of_a_prompt_share_the_compaction_time(monkeypatch):
    # Compacting each block takes 0.3 s of CPU time: the first two use up the
    # 0.5 s, so the third passes through
    compacted = compress_code_blocks(VALID_PYTHON)
    assert compacted != VALID_PYTHON
    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=0.0, cpu_step=0.3))
    assert compress_code_blocks(VALID_PYTHON * 3) == compacted * 2 + VALID_PYTHON


def test_python_compaction_time_counts_only_this_threads_cpu_time(monkeypatch):
    compacted = compress_code_blocks(VALID_PYTHON)
    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=1.0, cpu_step=0.001))
    assert compress_code_blocks(VALID_PYTHON * 3) == compacted * 3


def test_python_and_javascript_use_up_only_their_own_time(monkeypatch):
    python, javascript = compress_code_blocks(VALID_PYTHON), compress_code_blocks(VALID_JAVASCRIPT)
    # Each block's compacting, and each parse, takes 0.3 s of CPU time
    monkeypatch.setattr("compressor.code.time", Clocks(wall_step=0.0, cpu_step=0.3))
    assert (compress_code_blocks(VALID_PYTHON * 3 + VALID_JAVASCRIPT * 2)
            == python * 2 + VALID_PYTHON + javascript + VALID_JAVASCRIPT)
    assert (compress_code_blocks(VALID_JAVASCRIPT * 2 + VALID_PYTHON * 3)
            == javascript + VALID_JAVASCRIPT + python * 2 + VALID_PYTHON)


def test_python_after_quickly_rejected_code_is_still_compacted():
    broken = fenced("def broken(:\n")
    assert compress_code_blocks(broken * 3 + VALID_PYTHON) == broken * 3 + compress_code_blocks(VALID_PYTHON)


# One of each kind of scope: function, async function, class, lambda and the
# four kinds of comprehension
SCOPES = ("def f():\n\n    return 0\n", "async def f():\n\n    return 0\n", "class C:\n\n    x = 0\n",
          "x = lambda:  0\n", "x = [a  for a in b]\n", "x = {a  for a in b}\n", "x = {a: a  for a in b}\n",
          "x = (a  for a in b)\n")


def nested_functions(depth):
    return "".join("    " * level + f"def f{level}():\n\n" for level in range(depth)) + "    " * depth + "return 0\n"


def returns_through_finally(returns):
    # compile() writes the finally block, of 1,000 nodes, for each return and
    # twice more
    return ("def f(a):\n\n    try:\n" + "        if a:  return 1\n" * returns + "    finally:\n"
            + "        x  =  1\n" * 250)


def functions_in_try(functions):
    # Each function returns, but a return leaves its function, not the try
    # statement it's defined in
    return ("def f():\n\n    try:\n" + "".join(f"        def g{i}():  return 1\n" for i in range(functions))
            + "    finally:\n" + "        x  =  1\n" * 250)


def nested_finally(depth):
    # Each try statement in a finally block doubles the code compile() writes
    # for what that holds
    return "".join("    " * level + "try:\n" + "    " * level + "    x  =  1\n" + "    " * level + "finally:\n"
                   for level in range(depth)) + "    " * depth + "x  =  1\n"


def binding(names, reordered=False):
    # compile() writes code for each name a pattern binds, and for an
    # or-pattern code putting the names each alternative binds in the order
    # the first binds them
    pattern = "[" + ", ".join(f"v{i}" for i in range(names)) + "]"
    if reordered:
        pattern += " | [" + ", ".join(f"v{i}" for i in reversed(range(names))) + "]"
    return f"match x:\n\n    case {pattern}:\n        pass\n"


def keywords(count, form="f({})\n", value="0"):
    # compile() compares each keyword with all the others
    return form.format(", ".join(f"k{i}  =  {value}" for i in range(count)))


def names_used_further_in(count):
    # Each scope gets a copy of the names the functions around it bind, and a
    # function puts a cell in front of its code for each one used further in
    names = [f"v{i}" for i in range(count)]
    assigned, used = "  =  ".join(names), ", ".join(names)
    return f"def f():\n\n    {assigned}  =  0\n    return lambda: ({used})\n"


def declared_global(count):
    names = ", ".join(f"v{i}" for i in range(count))
    return f"global {names}\n\nf  =  lambda: 0\n"


def not_passed_on(count):
    # The names the module and a class bind are globals and attributes
    names = "  =  ".join(f"v{i}" for i in range(count))
    return f"{names}  =  0\n\nclass C:\n\n    {names}  =  0\n\n    def f(self):\n\n        return lambda: 0\n"


def pattern_values(count, keys=False):
    # compile() compares the constants with the same hash with each other,
    # and keeps those of patterns
    if keys:
        return "match x:\n\n    case {" + ", ".join(f"{i}:  _" for i in range(count)) + "}:\n        pass\n"
    return "match x:\n\n    case " + "  |  ".join(map(str, range(count))) + ":\n        pass\n"


def f_string(fields):
    return 'x  =  f"' + "{a}" * fields + '"\n'


def type_parameters(count):
    # The bound of each type parameter is evaluated in a scope of its own,
    # which sees all the type parameters
    return "def f[" + ", ".join(f"T{i}: int" for i in range(count)) + "]():\n\n    return 0\n"


def type_alias(names):
    # The value of a type alias is evaluated in a scope of its own, and the
    # alias is bound in the scope around it
    assigned = "  =  ".join(f"v{i}" for i in range(names - 1))
    return f"def f():\n\n    {assigned}  =  0\n    type A  =  int\n"


BEFORE_3_12 = pytest.mark.skipif(sys.version_info >= (3, 12), reason="Python 3.12 parses f-strings quickly")
TYPE_PARAMETERS = pytest.mark.skipif(sys.version_info < (3, 12), reason="type parameters are new in Python 3.12")


# Each pair is at a limit and just over it: 3,000 scopes (before Python 3.12
# compile() takes time growing with the square of the number of identical
# scopes on different lines), scopes nested 20 deep, and code that makes
# compile() write code for 100,000 nodes more than it has. That is 100,000
# nodes for 99 returns through the finally block, 74,000 and 147,000 for try
# statements nested 13 and 14 deep, 99,500 and 100,200 for 315 and 316 names
# bound, and 91,000 and 101,000 for 28 and 29 names bound in two orders, but
# only 1,000 for the returns of 100 functions defined in a try block, which
# don't make compile() write its finally block again. Then 1,000 keywords of a
# call, a class and a class pattern, a scope that sees 1,000 names a function
# binds or 1,000 names declared global, 1,000 values or keys of match
# patterns, and an f-string with 1,000 braces (only before Python 3.12 do
# f-strings take ast.parse long). Names the module and a class bind don't
# count. Since Python 3.12, the scopes of type parameters and type aliases
# count too: 1,000 type parameters with bounds, and a type alias in a function
# binding 1,000 names with it.
@pytest.mark.parametrize(("source", "compiled"), [
    ("".join(SCOPES) * 375, True),
    ("".join(SCOPES) * 375 + SCOPES[0], False),
    (nested_functions(20), True),
    (nested_functions(21), False),
    (returns_through_finally(99), True),
    (returns_through_finally(100), False),
    (nested_finally(13), True),
    (nested_finally(14), False),
    (binding(315), True),
    (binding(316), False),
    (binding(28, reordered=True), True),
    (binding(29, reordered=True), False),
    (functions_in_try(100), True),
    (keywords(1000), True),
    (keywords(1001), False),
    (keywords(1000, "class C({}):\n\n    pass\n"), True),
    (keywords(1001, "class C({}):\n\n    pass\n"), False),
    # Values of patterns have a limit of their own
    (keywords(1000, "match x:\n\n    case C({}):\n        pass\n", value="_"), True),
    (keywords(1001, "match x:\n\n    case C({}):\n        pass\n", value="_"), False),
    (names_used_further_in(1000), True),
    (names_used_further_in(1001), False),
    (declared_global(1000), True),
    (declared_global(1001), False),
    (not_passed_on(1001), True),
    (pattern_values(1000), True),
    (pattern_values(1001), False),
    (pattern_values(1000, keys=True), True),
    (pattern_values(1001, keys=True), False),
    (f_string(1000), True),
    pytest.param(f_string(1001), False, marks=BEFORE_3_12),
    pytest.param(type_parameters(1000), True, marks=TYPE_PARAMETERS),
    pytest.param(type_parameters(1001), False, marks=TYPE_PARAMETERS),
    pytest.param(type_alias(1000), True, marks=TYPE_PARAMETERS),
    pytest.param(type_alias(1001), False, marks=TYPE_PARAMETERS),
], ids=["3000-scopes", "3001-scopes", "scopes-20-deep", "scopes-21-deep", "99-returns-through-finally",
        "100-returns-through-finally", "finally-13-deep", "finally-14-deep", "315-names-bound", "316-names-bound",
        "28-names-reordered", "29-names-reordered", "returns-in-functions-in-try", "1000-keywords",
        "1001-keywords", "1000-class-keywords", "1001-class-keywords", "1000-pattern-keywords",
        "1001-pattern-keywords", "1000-names-used-further-in", "1001-names-used-further-in",
        "1000-names-declared-global", "1001-names-declared-global", "1001-names-not-passed-on",
        "1000-pattern-values", "1001-pattern-values", "1000-pattern-keys", "1001-pattern-keys",
        "1000-f-string-braces", "1001-f-string-braces", "1000-type-parameters", "1001-type-parameters",
        "1000-names-with-type-alias", "1001-names-with-type-alias"])
def test_python_that_compile_would_take_long_on_passes_through_uncompiled(monkeypatch, source, compiled):
    compiles = []

    def compile_(*args, **kwargs):
        compiles.append(args)
        return compile(*args, **kwargs)

    monkeypatch.setattr("compressor.code.compile", compile_, raising=False)
    result = contents(compress_code_blocks(fenced(source)))
    # Compared as bools: pytest's diff of strings this long would take minutes
    compacted, same_tree = result != source, ast.dump(ast.parse(result)) == ast.dump(ast.parse(source))
    assert compacted == compiled
    assert bool(compiles) == compiled
    assert same_tree


def test_python_is_compiled_without_its_constants(monkeypatch):
    # Ints that differ by a multiple of 2**61 - 1 have one hash, and compile()
    # compares the constants with the same hash it keeps with each other, at
    # each level of the tuples they are in
    items = [str(i * (2**61 - 1) + 1) for i in range(200)]
    for _ in range(20):
        items = [f"({item},)" for item in items]
    source = '"""Doc."""\n\nx  =  [' + ", ".join(items) + "]\n"
    compiled = []

    def compile_(tree, *args, **kwargs):
        compiled.append([node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)])
        return compile(tree, *args, **kwargs)

    monkeypatch.setattr("compressor.code.compile", compile_, raising=False)
    result = contents(compress_code_blocks(fenced(source)))
    # Compared as bools: pytest's diff of strings this long would take minutes
    compacted, same_tree = result != source, ast.dump(ast.parse(result)) == ast.dump(ast.parse(source))
    assert compacted
    assert same_tree
    assert compiled == [["Doc."]]


@pytest.mark.parametrize(("head", "kept", "compacted"), [
    ("from __future__ import annotations\n\n", True, True),
    ('"""Doc."""\n\nfrom __future__ import division\nfrom __future__ import generator_stop, annotations\n\n', True,
     True),
    ("", False, True),
    ("import os\n\nfrom __future__ import annotations\n\n", False, False),
    ("from .__future__ import annotations\n\n", sys.version_info < (3, 13), True),
], ids=["future-import", "docstring-and-future-imports", "no-future-import", "late-future-import",
        "relative-future-import"])
def test_python_annotations_keep_their_constants_only_under_the_future_import(monkeypatch, head, kept, compacted):
    # Under from __future__ import annotations compile() writes annotations
    # back as text, and compiles none, if the import is among the statements
    # the module starts with; before Python 3.13 one with dots counts too
    compiled = []

    def compile_(tree, *args, **kwargs):
        compiled.append(sorted(
            node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, int)
        ))
        return compile(tree, *args, **kwargs)

    monkeypatch.setattr("compressor.code.compile", compile_, raising=False)
    source = head + "def f(a:  1  =  2)  ->  3:\n    pass\n\n\nx:  4  =  5\n"
    result = contents(compress_code_blocks(fenced(source)))
    assert compiled == [[1, 3, 4] if kept else []]
    assert (result != source) == compacted
    assert ast.dump(ast.parse(result)) == ast.dump(ast.parse(source))


@pytest.mark.parametrize(("source", "compacted"), [
    ('"""Doc."""\n\nfrom __future__ import annotations\n\nx  =  1\n', True),
    ("1\n\nfrom __future__ import annotations\n\nx  =  1\n", False),
    ("match x:\n\n    case {1: a, 2: b}:\n        pass\n", True),
    ("match x:\n\n    case {1: a, 1.0: b}:\n        pass\n", False),
    ("match x:\n\n    case {True: a, 1: b}:\n        pass\n", False),
    ("match x:\n\n    case -1  |  1+2j:\n        pass\n", True),
    ('x  =  f"{1  +  2:>{10}}"\n', True),
    ('from __future__ import annotations\n\nx:  f"a{b}"  =  1\n', True),
    ('from __future__ import annotations\n\ndef f(a:  dict[str,  f"{b!r:>{10}}"]):\n    pass\n', True),
    pytest.param('from __future__ import annotations\n\nx:  t"a{b:>{10}}"  =  1\n', True, marks=SINCE_3_14),
], ids=["docstring-before-future-import", "number-before-future-import", "distinct-keys", "equal-keys",
        "true-and-one-keys", "negative-and-complex-values", "f-string", "f-string-annotation",
        "f-string-format-spec-annotation", "t-string-annotation"])
def test_python_keeps_the_constants_that_can_make_it_invalid(source, compacted):
    # A docstring may come before a __future__ import, a number may not, a
    # mapping pattern can't have two equal keys, -1 and 1+2j must compute to
    # constants, and annotations are written back as text, with the text of
    # their f-strings and t-strings
    result = contents(compress_code_blocks(fenced(source)))
    assert (result != source) == compacted
    assert ast.dump(ast.parse(result)) == ast.dump(ast.parse(source))


def test_python_that_compile_raises_system_error_for_passes_through(monkeypatch):
    # compile() raises SystemError for some trees ast.parse doesn't return
    def compile_(*args, **kwargs):
        raise SystemError("unexpected")

    monkeypatch.setattr("compressor.code.compile", compile_, raising=False)
    source = "x  =  1\n"
    assert contents(compress_code_blocks(fenced(source))) == source


def ordinary_python(size):
    """Python like a real module's, of classes with distinct names, up to size bytes."""
    units, total = [], 0
    while True:
        unit = (f"class Account{len(units)}:\n"
                f"    \"\"\"A customer's account.\"\"\"\n\n"
                f"    def __init__(self, owner, balance=0):\n"
                f"        self.owner = owner\n"
                f"        self.balance = balance\n\n"
                f"    def deposit(self, amount):\n"
                f"        # amounts are in cents\n"
                f"        if amount <= 0:\n"
                f"            raise ValueError(\"amount must be positive\")\n"
                f"        self.balance += amount\n"
                f"        return self.balance\n\n\n")
        if total + len(unit) > size:
            return "".join(units)
        units.append(unit)
        total += len(unit)


def test_python_up_to_80_kb_is_compacted_and_larger_passes_through():
    source = ordinary_python(80_000)
    assert 79_000 < len(source.encode()) <= 80_000
    assert source.count("\n") > 3000
    compressed = contents(compress_code_blocks(fenced(source)))
    larger = fenced(source + "x  =  1\n" * 200)
    # Compared as bools: pytest's diff of strings this long would take minutes
    same_tree = ast.dump(ast.parse(compressed)) == ast.dump(ast.parse(source))
    unchanged = compress_code_blocks(larger) == larger
    assert len(compressed) < len(source)
    assert same_tree
    assert unchanged


PROJECT = Path(__file__).resolve().parents[1]


def run_python(option, script, stdin):
    """Run script with the warning option -W option in an interpreter of its own.

    pytest saves and restores the warning filters around each test, so only
    there are the filters compressor.code sets when imported in effect.
    """
    return subprocess.run([sys.executable, "-W", option, "-c", script], input=stdin, cwd=PROJECT,
                          capture_output=True, text=True, timeout=120)


def test_javascript_parse_time_limit_warns_nothing():
    # Setting a parser's timeout_micros is deprecated in py-tree-sitter 0.25 and warns
    script = (
        "import sys\n"
        "from compressor.code import compress_code_blocks\n"
        "prompt = sys.stdin.read()\n"
        "print(compress_code_blocks(prompt) != prompt)\n"
        "from tree_sitter import Parser\n"
        "try:\n"
        "    Parser().timeout_micros = 1\n"  # the same warning from other code still shows
        "except DeprecationWarning as warning:\n"
        "    print(warning)\n"
    )
    result = run_python("error::DeprecationWarning", script, VALID_JAVASCRIPT)
    assert (result.returncode, result.stdout, result.stderr) == (0, "True\nUse the progress_callback in parse()\n", "")


# Python warns about the regex's invalid escape sequences as it parses them (a
# DeprecationWarning before Python 3.12, a SyntaxWarning since), and about "is"
# with a literal as it compiles it. A backslash before a brace in an f-string
# is an invalid escape sequence too, and since Python 3.12 tokenize also warns
# about it
PYTHON_WITH_WARNINGS = {
    "invalid escape": (
        'import re\n\n\ndef parse_date(text):\n    match = re.search("(\\d{4})-(\\d{2})", text)\n'
        "    if match is None:\n        return None\n    return tuple(\n        int(part) for part in match.groups()\n    )\n"
    ),
    "is with a literal": (
        "def is_empty(items):\n    if len(items) is 0:\n        return True\n    return all(\n"
        "        item is None for item in items\n    )\n"
    ),
    "backslash before a brace": (
        'def latex(command, text):\n    if not text:\n        return text\n    return f"\\{command}{{{text}}}"\n'
    ),
}


@pytest.mark.parametrize("option", ["default", "error"])
@pytest.mark.parametrize("source", PYTHON_WITH_WARNINGS.values(), ids=PYTHON_WITH_WARNINGS)
def test_python_with_warnings_is_compacted_silently(option, source):
    # Shown, the warning was printed for each request; -W error made it a
    # SyntaxError, so the code wasn't compacted
    script = (
        "import sys\n"
        "from compressor.code import compress_code_blocks\n"
        "prompt = sys.stdin.read()\n"
        "print([compress_code_blocks(prompt) != prompt for request in range(3)])\n"
    )
    result = run_python(option, script, fenced(source))
    assert (result.returncode, result.stdout, result.stderr) == (0, "[True, True, True]\n", "")


def test_python_with_warnings_still_warns_elsewhere():
    # exec() names code "<string>" too, as tokenize does: only tokenize's
    # warning, about a backslash before a brace, is ignored for it
    sources = [(source, "<prompt>") for source in PYTHON_WITH_WARNINGS.values()]
    sources.append((PYTHON_WITH_WARNINGS["invalid escape"], "<string>"))
    script = (
        "import compressor.code\n"
        f"for source, filename in {sources!r}:\n"
        "    try:\n"
        "        compile(source, filename, 'exec')\n"
        "    except SyntaxError:\n"  # what -W error makes the warning
        "        print('warned')\n"
    )
    result = run_python("error", script, "")
    assert (result.returncode, result.stdout, result.stderr) == (0, "warned\n" * len(sources), "")


# tokenize's warning about a backslash before a brace, as Python 3.12 and 3.13
# word it and as 3.14 does
BRACE_ESCAPE_WARNINGS = {
    "3.12": "invalid escape sequence '\\{'",
    "3.14": '"\\{" is an invalid escape sequence. Such sequences will not work in the future. '
            'Did you mean "\\\\{"? A raw string is also an option.',
}


@pytest.mark.parametrize("message", BRACE_ESCAPE_WARNINGS.values(), ids=BRACE_ESCAPE_WARNINGS)
def test_tokenize_warning_about_a_brace_is_ignored_as_each_python_words_it(message):
    # This interpreter may word it either way or not warn at all, so the warnings
    # are sent as tokenize sends them; the same warning about \d still shows
    messages = [message, message.replace("{", "}"), message.replace("{", "d")]
    script = (
        "import warnings\n"
        "import compressor.code\n"
        f"for message in {messages!r}:\n"
        "    try:\n"
        "        warnings.warn_explicit(message, SyntaxWarning, '<string>', 1)\n"
        "        print('ignored')\n"
        "    except SyntaxWarning:\n"
        "        print('warned')\n"
    )
    result = run_python("error", script, "")
    assert (result.returncode, result.stdout, result.stderr) == (0, "ignored\nignored\nwarned\n", "")


def test_multiple_fences_only_change_supported_bodies():
    python = "def f():\n    return 42\n"
    javascript = "function f( ) {\n    return 42;\n}\n"
    prefix = "Please compare:\n\n"
    middle = "\nThis prose  has   meaningful spacing.\n"
    unknown = "```text\n```python\nnot actually code\n```\n"
    prompt = prefix + fenced(python) + middle + fenced(javascript, "js") + unknown
    result = compress_code_blocks(prompt)
    assert result.startswith(prefix)
    assert middle in result
    assert result.endswith(unknown)
    assert len(result) < len(prompt)


@pytest.mark.parametrize("prompt", [
    "plain prose  with   spacing\n",
    "```python\ndef f():\n    return 42\n",
    "```sql\nSELECT   *   FROM table;\n```\n",
    "```\ndef f():\n    return 42\n```\n",
    "````python\ndef f():\n    return '```'\n```\n",  # closing fence is too short
])
def test_unknown_or_unclosed_fences_pass_through(prompt):
    assert compress_code_blocks(prompt) == prompt


def test_long_fence_and_tilde_fences():
    prompt = "````python\ndef f():\n    return '```'\n````\n~~~js\nfunction f( ) {\n    return 1;\n}\n~~~\n"
    result = compress_code_blocks(prompt)
    assert result.startswith("````python\n")
    assert "\n````\n~~~js\n" in result
    assert result.endswith("\n~~~\n")
    assert len(result) < len(prompt)


@pytest.mark.parametrize(("prompt", "expected"), [
    ("1. My function:\n\n   ```js\n   function total( items ) {\n       return items.length;\n   }\n   ```\n"
     "2. Why does it return undefined?\n",
     "1. My function:\n\n   ```js\n   function total(items){\n   return items.length;\n   }\n   ```\n"
     "2. Why does it return undefined?\n"),
    ("- Install step:\n\n  ```js\n  const app = express( );\n  app.listen( 3000 );\n  ```\n"
     "- Then open the browser.\n",
     "- Install step:\n\n  ```js\n  const app = express();\n  app.listen(3000);\n  ```\n"
     "- Then open the browser.\n"),
    ("- Code:\n\n  ```python\n  def f():\n\n      return 1\n  ```\n- Done.\n",
     "- Code:\n\n  ```python\n  def f ():\n   return 1 \n  ```\n- Done.\n"),
], ids=["numbered", "bullet", "python"])
def test_indented_fences_keep_their_indentation(prompt, expected):
    result = compress_code_blocks(prompt)
    assert result == expected
    markdown = pytest.importorskip("markdown_it").MarkdownIt("commonmark")

    def fences(text):
        return [(item.info, item.content) for item in markdown.parse(text) if item.type == "fence"]

    # The same code a fence at the top level compresses to
    assert fences(result) == [
        (info, contents(compress_code_blocks(fenced(content, info)))) for info, content in fences(prompt)
    ]


@pytest.mark.parametrize("prompt", [
    # CommonMark ends the item at "def f():" or "const app", and compacting would indent them into it
    "- Code:\n\n  ```python\ndef f():\n        return 1\n  ```\n- Done.\n",
    "- Code:\n\n  ```js\nconst app = express( );\n  app.listen( 3000 );\n  ```\n- Done.\n",
    # a fence isn't known to be in a list item, so also at the top level
    "  ```python\ndef f():\n        return 1\n  ```\n",
    "- Code:\n\n  ```js\n\tconst app = express( );\n  ```\n- Done.\n",
], ids=["python-list-item", "js-list-item", "top-level", "tab"])
def test_code_indented_less_than_its_fence_passes_through(prompt):
    assert compress_code_blocks(prompt) == prompt


def test_oversized_code_passes_through():
    prompt = fenced("# " + "x" * 256_000 + "\n")
    assert compress_code_blocks(prompt) == prompt


def test_vertical_tab_inside_literal_does_not_close_markdown_fence():
    source = 'def example():\n    return """first\x0b```\nlast"""\n'
    prompt = fenced(source)
    compressed = contents(compress_code_blocks(prompt))
    assert payload(compressed) == payload(source)
    assert ast.dump(ast.parse(compressed)) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("prompt", [
    "~~~python\nx = (  # note\n    ~~~\n    y\n)\n~~~\nAfter.\n",
    "~~~python\nx = (1 + \\\n     ~~~\n     y)  # note\n~~~\nAfter.\n",
    "- Code:\n\n  ~~~python\n  x = (  # note\n      ~~~\n      y\n  )\n  ~~~\n- After.\n",
    # In the item, the compacted line "    ~~~~" would be indented 1 space
    "1. Code:\n\n   ~~~python\n   if ok:\n       x = [  # note\n               ~~~~\n               y,\n"
    "       ]\n   ~~~\n2. After.\n",
    "```js\nconst a = tag\n    ```\n`;\n```\nAfter.\n",
    "~~~js\nconst a = (\n    ~~~\n    b\n);\n~~~\nAfter.\n",
], ids=["python-brackets", "python-backslash", "python-list-item", "python-list-item-block", "js-template",
        "js-brackets"])
def test_code_that_would_close_its_fence_passes_through(prompt):
    # Indented 4 spaces, the line of fence characters is code. Compacted, it
    # would close the fence, and the code after it would be read as prose.
    assert compress_code_blocks(prompt) == prompt
    markdown = pytest.importorskip("markdown_it").MarkdownIt("commonmark")
    assert [item.type for item in markdown.parse(prompt)].count("fence") == 1


@pytest.mark.parametrize(("prompt", "expected"), [
    ('1. Look:\n\n   ```python\n   s = """\n    ```\n   """\n   ```\n2. Next.\n', ['s = """\n', ""]),
    # compacting would join the line into "x =(~~~y )", which closes nothing
    ("1. Look:\n\n   ~~~python\n   x = (\n    ~~~\n   y)\n   ~~~\n2. Next.\n", ["x = (\n", ""]),
], ids=["string", "joined"])
def test_fence_closed_by_a_line_indented_from_its_list_item_passes_through(prompt, expected):
    # The item's content starts at column 3, so a fence line indented 4 spaces closes the fence
    assert compress_code_blocks(prompt) == prompt
    markdown = pytest.importorskip("markdown_it").MarkdownIt("commonmark")
    assert [item.content for item in markdown.parse(prompt) if item.type == "fence"] == expected
