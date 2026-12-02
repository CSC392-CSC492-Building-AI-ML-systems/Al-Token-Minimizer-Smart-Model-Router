"""Conservative, parser-checked compression of fenced Python and JavaScript.

Only structural whitespace is shortened. Comments, docstrings, strings, regexes,
and template literals can carry information needed to answer the prompt, so they
are retained, and each comment stays next to the code it describes. A candidate
is accepted only if its syntax and literal tokens are unchanged and it is
shorter. This preserves syntax, not source coordinates or source-reflection
results (for example JavaScript Function.toString()).
"""

import ast
import contextlib
import io
import re
import sys
import time
import token
import tokenize
import warnings

from tree_sitter import Language, Parser
import tree_sitter_javascript


_JAVASCRIPT = Language(tree_sitter_javascript.language())
_MAX_CODE_BYTES = 256_000
# Tree-sitter holds the GIL while it parses, so no other request runs, and on
# some invalid code under the size cap its error recovery takes minutes. All
# the JavaScript of one text gets this many seconds of parsing, in CPU time
# (see _CPUTime); valid code at the size cap takes under 0.1 s.
_JS_PARSE_SECONDS = 0.5
# All the Python of one text gets this many seconds of compacting, apart from
# the JavaScript's and counted the same way. compile() holds the GIL too and
# can't be stopped part way, so a block that starts in time runs to the end,
# and the limits below keep that short: at them the slowest code found takes
# about 0.6 s, and real code at the size cap (about 2,000 lines) under 0.2 s.
# Code that takes ast.parse or compile() longer is described in
# _parses_quickly, _compiles_quickly and _constants_hidden.
_PYTHON_SECONDS = 0.5
_MAX_PYTHON_BYTES = 80_000
_MAX_PYTHON_SCOPES = 3_000
_MAX_PYTHON_DEPTH = 20
_MAX_PYTHON_NAMES = 1_000
_MAX_PYTHON_KEYWORDS = 1_000
_MAX_PYTHON_PATTERN_VALUES = 1_000
_MAX_PYTHON_FIELDS = 1_000
_MAX_PYTHON_EXTRA_NODES = 100_000
_PYTHON_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# Python 3.12 and later have type parameters, which the scopes in their class,
# function or type alias can use, like names declared global or nonlocal,
# whatever scope they are in. The bound of each type parameter, and the value
# of each type alias, is evaluated in a scope of its own.
_PYTHON_TYPE_PARAMETERS = tuple(
    getattr(ast, name) for name in ("TypeVar", "ParamSpec", "TypeVarTuple") if hasattr(ast, name)
)
_PYTHON_TYPE_ALIASES = (ast.TypeAlias,) if hasattr(ast, "TypeAlias") else ()
_PYTHON_SCOPES = (
    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    + _PYTHON_COMPREHENSIONS + _PYTHON_TYPE_PARAMETERS + _PYTHON_TYPE_ALIASES
)
_PYTHON_DECLARATIONS = (ast.Global, ast.Nonlocal) + _PYTHON_TYPE_PARAMETERS
# The nodes _compiles_quickly looks into: scopes, nodes that bind or declare
# names, and those with keywords or pattern values it counts
_PYTHON_CHECKED = {
    ast.Name, ast.arg, ast.alias, ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping, ast.NamedExpr,
    ast.Call, ast.MatchClass, ast.MatchValue, *_PYTHON_SCOPES, *_PYTHON_DECLARATIONS,
}
# What _constants_hidden puts in the place of every constant it hides
_EMPTY_LIST = ast.List([], ast.Load(), lineno=1, col_offset=0, end_lineno=1, end_col_offset=0)
# The field holding the annotation of each node that has one
_ANNOTATIONS = {
    ast.arg: "annotation", ast.AnnAssign: "annotation", ast.FunctionDef: "returns", ast.AsyncFunctionDef: "returns",
}
# Before Python 3.13 compile() takes from .__future__ import as a __future__
# import too
_RELATIVE_FUTURE = sys.version_info < (3, 13)
_PYTHON_EXITS = (ast.Return, ast.Break, ast.Continue)
_PYTHON_BLOCKS = (ast.stmt, ast.excepthandler, ast.match_case)
_OPEN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)$")
_LINES = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_PYTHON_DIRECTIVE = re.compile(
    r"^#!|\b(?:noqa|type\s*:|pylint\s*:|fmt\s*:|isort\s*:|pyright\s*:|"
    r"mypy\s*:|ruff\s*:|pyre-|coding\s*[:=])", re.IGNORECASE,
)
_SOURCE_REFLECTION = {"getsource", "getsourcelines", "getframeinfo", "__code__", "__traceback__"}
_PYTHON_LAYOUT = {
    token.ENDMARKER, token.INDENT, token.DEDENT, token.NEWLINE, tokenize.NL,
}
# Python 3.12 and later tokenize the parts of an f-string (PEP 701), and 3.14
# those of a t-string. Earlier versions return one STRING token for each.
_STRING_STARTS = {getattr(token, name) for name in ("FSTRING_START", "TSTRING_START") if hasattr(token, name)}
_STRING_ENDS = {getattr(token, name) for name in ("FSTRING_END", "TSTRING_END") if hasattr(token, name)}
_F_STRING = re.compile(r"[rR]?[fF]")
# Treat these entire nodes as opaque, including whitespace within literals.
_JS_OPAQUE = {"string", "template_string", "regex", "comment", "hash_bang_line", "jsx_text"}
_JS_DELIMITERS = {b"(", b")", b"[", b"]", b"{", b"}", b",", b";", b":"}


def _python_tokens(source):
    return list(tokenize.generate_tokens(io.StringIO(source).readline))


def _python_payload(tokens):
    return [(item.type, item.string) for item in tokens if item.type not in _PYTHON_LAYOUT]


def _whole_strings(tokens, source):
    """Replace the tokens of each f-string with one STRING token of its source text.

    That is the token earlier Python versions return, so an f-string is copied
    as written, like any other string, whichever version runs this.
    """
    lines = io.StringIO(source).readlines()
    result, nested = [], 0
    for item in tokens:
        if item.type in _STRING_STARTS:
            nested += 1
            if nested == 1:
                first = item
        elif item.type in _STRING_ENDS:
            nested -= 1
            if not nested:
                (row, column), (end_row, end_column) = first.start, item.end
                text = "".join(lines[row - 1:end_row])
                text = text[column:len(text) - len(lines[end_row - 1]) + end_column]
                result.append(tokenize.TokenInfo(token.STRING, text, first.start, item.end, first.line))
                continue
        if not nested:
            result.append(item)
    return result


def _f_string_nodes(tree):
    """Yield every node inside an f-string in tree once, however deep they nest.

    Python 3.12 and later allow f-strings nested about 150 deep (PEP 701), so
    walking each one again for every f-string around it could read a node 150
    times.
    """
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.JoinedStr):
            yield from ast.walk(node)
        else:
            pending.extend(ast.iter_child_nodes(node))


def _join_python(tokens):
    """Join tokens with the spacing of tokenize.untokenize's compat mode.

    That is a space after each name and number and between adjacent strings,
    and one space of indentation per block. A comment refers to the code on
    its lines, so a statement that contains one keeps its line breaks, also
    backslash continuations, which have no token untokenize could write. A
    comment on a line of its own is indented to the deepest block its own
    indentation reaches.
    """
    parts, levels, previous, after = [], [""], None, 0
    statement = keep_lines = False
    for index, item in enumerate(tokens):
        kind = item.type
        if kind == token.INDENT:
            levels.append(item.string)
            continue
        if kind == token.DEDENT:
            levels.pop()
            continue
        if kind == token.ENDMARKER:
            break
        depth = len(levels) - 1
        if kind == token.NEWLINE:
            statement = keep_lines = False
        elif kind == tokenize.NL:
            # NEWLINE ends a Python statement. NL is optional layout, except
            # when it terminates a comment or is in a statement with one.
            if not keep_lines and (previous is None or previous.type != tokenize.COMMENT):
                continue
        elif previous is None or previous.type in (token.NEWLINE, tokenize.NL):
            if not statement and kind == tokenize.COMMENT:
                # tokenize emits comment lines before the INDENT or DEDENT of
                # the next statement, so a block opened there counts too.
                after = max(after, index + 1)
                while tokens[after].type in (tokenize.COMMENT, tokenize.NL):
                    after += 1
                opened = [tokens[after].string] if tokens[after].type == token.INDENT else []
                indentation = item.line[:item.start[1]]
                depth = max(i for i, level in enumerate(levels + opened) if indentation.startswith(level))
            elif not statement:
                statement, end = True, index
                while tokens[end].type not in (token.NEWLINE, token.ENDMARKER):
                    end += 1
                keep_lines = any(tokens[i].type == tokenize.COMMENT for i in range(index, end))
            parts.append(" " * depth)
        elif keep_lines and item.start[0] > previous.end[0]:
            # The line was continued with a backslash, which has no token.
            parts.append("\\\n" + " " * depth)
        elif kind == token.STRING and previous.type == token.STRING:
            parts.append(" ")
        parts.append(item.string + " " if kind in (token.NAME, token.NUMBER) else item.string)
        previous = item
    return "".join(parts)


# Python warns about some valid code each time it parses or compiles it, such
# as an invalid escape sequence in a plain string (a DeprecationWarning before
# Python 3.12) or "is" with a literal. Shown, such a warning would be printed
# for every request with that code, and -W error would make it a SyntaxError
# and leave the code uncompacted. So the code is parsed and compiled as this
# file, and warnings about it are ignored, once here, as
# warnings.catch_warnings isn't thread-safe. Since Python 3.12 tokenize warns
# too, about a backslash before a brace in an f-string, and it can't be given a
# filename: it always says "<string>", which exec() uses as well. So for
# "<string>" only that warning is ignored, by its message, in both of its
# wordings: invalid escape sequence '\{' (3.12 and 3.13), and "\{" is an
# invalid escape sequence. ... (since 3.14).
_PYTHON_FILENAME = "<compression>"
warnings.filterwarnings("ignore", category=SyntaxWarning, module=re.escape(_PYTHON_FILENAME) + r"\Z")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=re.escape(_PYTHON_FILENAME) + r"\Z")
warnings.filterwarnings(
    "ignore", message=r"""invalid escape sequence '\\[{}]'|"\\[{}]" is an invalid escape sequence""",
    category=SyntaxWarning, module=r"<string>\Z",
)


def _pattern_nodes(pattern):
    """Return the number of nodes compile() writes code for in a match pattern, at most.

    For each name the pattern binds, compile() writes code moving the value
    under those the pattern has still to match, and for each alternative of
    an or-pattern after the first, code putting the bound names in the
    first's order: up to the cube of their number.
    """
    nodes = names = alternatives = 0
    for node in ast.walk(pattern):
        nodes += 1
        names += getattr(node, "name", None) is not None or getattr(node, "rest", None) is not None
        if isinstance(node, ast.MatchOr):
            alternatives += len(node.patterns) - 1
    return nodes + names * nodes + alternatives * names ** 3 // 2


def _written_nodes(node):
    """Return the number of nodes compile() writes code for in node, at most, and its exits.

    compile() writes the code of a finally block for the normal path, for the
    exception path, and again for each return, break and continue it writes
    in the try block (all count here, even a break out of a loop in it), so
    each try statement in a finally block doubles the code of what it holds.
    """
    nodes, exits = 1, int(isinstance(node, _PYTHON_EXITS))
    final = {id(statement) for statement in getattr(node, "finalbody", ())}
    final_nodes = final_exits = 0
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _PYTHON_BLOCKS):
            child_nodes, child_exits = _written_nodes(child)
        elif isinstance(child, ast.pattern):
            child_nodes, child_exits = _pattern_nodes(child), 0
        else:  # an expression, which holds no statements
            child_nodes, child_exits = sum(1 for _ in ast.walk(child)), 0
        if id(child) in final:
            final_nodes, final_exits = final_nodes + child_nodes, final_exits + child_exits
        else:
            nodes, exits = nodes + child_nodes, exits + child_exits
    copies = 2 + exits
    nodes, exits = nodes + copies * final_nodes, exits + copies * final_exits
    # No exit leaves a function or class
    return nodes, 0 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else exits


class _Scope:
    """A scope of a tree, and the names it passes to the scopes in it."""

    def __init__(self, node, outer=None):
        self.outer = outer
        self.depth = outer.depth + 1 if outer else 0
        # Lambdas, comprehensions and the scopes of type parameters and type
        # aliases are functions too. The names a class or the module binds
        # aren't passed on: methods don't see a class's, and the module's are
        # globals.
        self.function = isinstance(node, _PYTHON_SCOPES) and not isinstance(node, ast.ClassDef)
        self.comprehension = isinstance(node, _PYTHON_COMPREHENSIONS)
        self.names = set()
        self.visible = 0


def _bound_names(node):
    """Return the names node binds, or declares global or nonlocal, in its scope."""
    if isinstance(node, ast.Name):
        return () if isinstance(node.ctx, ast.Load) else (node.id,)
    if isinstance(node, ast.arg):
        return (node.arg,)
    if isinstance(node, ast.alias):  # import a.b binds a
        return (node.asname or node.name.partition(".")[0],)
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return node.names
    if isinstance(node, _PYTHON_TYPE_ALIASES):  # type A = ... binds A
        return (node.name.id,)
    # The name of a function, class, exception, match capture or type parameter
    return [name for name in (getattr(node, "name", None), getattr(node, "rest", None)) if isinstance(name, str)]


@contextlib.contextmanager
def _constants_hidden(tree):
    """Put an empty list in the place of each constant of tree that can't make compile() reject it, until the block ends.

    compile() keeps the constants of code in dicts, comparing those with the
    same hash with each other, and merges each level of a tuple of constants
    with those it keeps. Ints that differ by a multiple of 2**61 - 1 have one
    hash, as can floats, complex numbers and tuples chosen for it: 80 KB of
    such ints took it 1.5 s when each was in 20 nested 1-tuples, and 3.8 s
    when in 50. Merging a tuple takes time growing with the square of its
    levels too: 80 KB of tuples of distinct ints nested 190 deep took 1.9 s.
    An empty list isn't a constant. A constant can only make compile() reject
    code as a statement (a docstring may come before a __future__ import), in
    a match pattern (a mapping pattern can't have two equal keys, and -1 must
    compute to a constant), or in an annotation under from __future__ import
    annotations, which compile() writes back as text: it can't write an int of
    over 4,300 digits, and raises SystemError if the text of an f-string or
    t-string in one isn't a constant. So those are kept: compile() ignores
    constant statements other than docstrings and compiles no annotation it
    writes back as text, and _compiles_quickly counts the values of patterns.
    With the constants hidden compile() warns about some code differently,
    such as a list subscripted by an int, but this module ignores the
    warnings of compile().

    The same empty list stands in for every constant. The garbage collector
    goes through every object a process holds, more often the more objects
    are made, and in a process with the libraries of the server a new list for
    each constant made blocks of 80 KB of constants take up to 0.13 s more.
    compile() doesn't change the tree, so the constants are put back after,
    and the tree needn't be parsed again for it.
    """
    annotations_kept = _annotations_as_text(tree)
    parents, keys, constants = [], [], []
    pending = [tree]
    try:
        while pending:
            node = pending.pop()
            annotation = _ANNOTATIONS.get(type(node)) if annotations_kept else None
            for field in node._fields:
                if field == annotation:
                    continue
                value = getattr(node, field)
                if isinstance(value, list):
                    for index, child in enumerate(value):
                        if isinstance(child, ast.Constant):
                            parents.append(value)
                            keys.append(index)
                            constants.append(child)
                            value[index] = _EMPTY_LIST
                        elif isinstance(child, ast.AST) and not isinstance(child, ast.pattern):
                            pending.append(child)
                elif isinstance(value, ast.Constant):
                    if not isinstance(node, ast.Expr):  # the constant of a statement is kept
                        parents.append(node)
                        keys.append(field)
                        constants.append(value)
                        setattr(node, field, _EMPTY_LIST)
                elif isinstance(value, ast.AST) and not isinstance(value, ast.pattern):
                    pending.append(value)
        yield
    finally:
        for parent, key, constant in zip(parents, keys, constants):
            if isinstance(parent, list):
                parent[key] = constant
            else:
                setattr(parent, key, constant)


def _annotations_as_text(tree):
    """Whether compile() writes the annotations of tree back as text, under from __future__ import annotations.

    compile() takes __future__ imports only from the statements a module
    starts with, after its docstring. It rejects any later one, but before
    Python 3.14 only once it has compiled the code before it, annotations
    included.
    """
    body = tree.body
    docstring = int(
        bool(body) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )
    for statement in body[docstring:]:
        if not (
            isinstance(statement, ast.ImportFrom) and statement.module == "__future__"
            and (statement.level == 0 or _RELATIVE_FUTURE)
        ):
            return False
        if any(alias.name == "annotations" for alias in statement.names):
            return True
    return False


def _compiles_quickly(tree):
    """Whether compile() takes little time and memory for tree, judging by the tree alone.

    Before Python 3.12, compile() takes time growing with the square of the
    number of identical scopes (functions, classes, lambdas and comprehensions)
    on different lines: 80 KB of lambda:0 lines took 0.9 s. A name that a scope
    uses from further out is passed through each scope between, and 47 KB of
    1,000 nested lambdas using 3,000 names took 10 s. And compile() writes
    code for some nodes many times over (see _written_nodes and _pattern_nodes):
    2 KB of try statements nested 17 deep in finally blocks took it 0.3 s and
    400 MB of memory, and a 3 KB match pattern binding 300 names in two orders
    350 MB. In 17,500 files of the standard library and installed packages,
    code has up to about 1,100 scopes, nested up to 6 deep, and makes compile()
    write code for up to about 1,200 nodes more than it has.

    Code with thousands of some nodes takes compile() long too. Each scope
    gets a copy of the names it can use from the scopes around it, those the
    functions around it bind and those declared global or nonlocal, and a
    function puts a cell in front of its code for each of its names used
    further in, moving that code each time. A function binding 14,100 names
    with 3,000 lambdas in it took 0.66 s, and one binding 6,860 names that a
    function 19 scopes in uses, and making 31 KB of calls, 0.58 s. compile()
    compares each keyword of a call, class or class pattern with all the
    others, and a call with 13,900 keyword arguments took 0.95 s. It compares
    constants with the same hash with each other too, and _constants_hidden
    leaves it those of match patterns: 4,800 complex numbers with one hash,
    such as 2000006-2j and 3000009-3j, as the values of a pattern took
    0.31 s. So no scope may see over 1,000 names, no node have over 1,000
    keywords, and the patterns have at most 1,000 values and keys in all. In
    those files scopes see up to 183 names, nodes have up to 88 keywords, and
    patterns have up to 28 values and keys.
    """
    nodes = values = 0
    module, scopes = _Scope(tree), []
    pending = [(tree, module)]
    while pending:
        node, scope = pending.pop()
        nodes += 1
        # Most nodes are of none of these types, which a set tells quickest
        if type(node) in _PYTHON_CHECKED:
            if isinstance(node, (ast.Call, ast.ClassDef, ast.MatchClass)):
                keywords = node.kwd_attrs if isinstance(node, ast.MatchClass) else node.keywords
                if len(keywords) > _MAX_PYTHON_KEYWORDS:
                    return False
            elif isinstance(node, ast.MatchValue):
                values += 1
            elif isinstance(node, ast.MatchMapping):
                values += len(node.keys)
            if scope.function or isinstance(node, _PYTHON_DECLARATIONS):
                scope.names.update(_bound_names(node))
            if isinstance(node, ast.NamedExpr):
                # In a comprehension the target is bound in the first scope
                # around it that isn't one, and in a default of a function in
                # the scope around the function, so it counts in those too
                outer = scope.outer
                while outer is not None:
                    outer.names.add(node.target.id)
                    outer = outer.outer if outer.comprehension else None
            if isinstance(node, _PYTHON_SCOPES):
                scope = _Scope(node, scope)
                scopes.append(scope)
                if scope.depth > _MAX_PYTHON_DEPTH or len(scopes) > _MAX_PYTHON_SCOPES:
                    return False
        for child in ast.iter_child_nodes(node):
            pending.append((child, scope))
    if values > _MAX_PYTHON_PATTERN_VALUES:
        return False
    for scope in scopes:  # each after the scope it is in
        scope.visible = scope.outer.visible + len(scope.outer.names)
        if scope.visible > _MAX_PYTHON_NAMES:
            return False
    return _written_nodes(tree)[0] - nodes <= _MAX_PYTHON_EXTRA_NODES


def _parses_quickly(tokens):
    """Whether ast.parse takes little time for the code of tokens.

    Before Python 3.12, ast.parse takes time growing with the number of
    replacement fields of an f-string times its length: an 80 KB f-string of
    26,600 {a} fields took 0.36 s, each time it was parsed. So no f-string
    may have over 1,000 braces, escaped ones included. In the files described
    in _compiles_quickly, f-strings have up to 86.
    """
    return not any(
        item.type == token.STRING and _F_STRING.match(item.string) and item.string.count("{") > _MAX_PYTHON_FIELDS
        for item in tokens
    )


def _compress_python(source):
    try:
        original_tokens = _python_tokens(source)
        if not _parses_quickly(original_tokens):
            return source
        original = ast.parse(source, _PYTHON_FILENAME, type_comments=True)
        if not _compiles_quickly(original):
            return source
        # ast.parse alone also accepts incomplete executable contexts such as
        # a top-level return. Compiling checks them without executing anything.
        with _constants_hidden(original):
            compile(original, _PYTHON_FILENAME, "exec")
        if any(
            (item.type == tokenize.COMMENT and _PYTHON_DIRECTIVE.search(item.string))
            or (item.type == token.NAME and item.string in _SOURCE_REFLECTION)
            for item in original_tokens
        ) or any(
            # Python 3.10 and 3.11 return an f-string as one STRING token, so
            # the names in its replacement fields are only found in the AST.
            {getattr(node, "id", None), getattr(node, "attr", None), getattr(node, "arg", None)} & _SOURCE_REFLECTION
            for node in _f_string_nodes(original)
        ):
            # Tool directives can depend on line numbers and indentation, which
            # AST equality alone does not capture. Source reflection does too.
            return source
        tokens = _whole_strings(original_tokens, source)
        candidate = _join_python(tokens)
        if len(candidate) >= len(source):
            return source
        parsed = ast.parse(candidate, _PYTHON_FILENAME, type_comments=True)
        if ast.dump(original) != ast.dump(parsed):
            return source
        if _python_payload(tokens) != _python_payload(_whole_strings(_python_tokens(candidate), candidate)):
            return source
        return candidate
    # compile() raises SystemError for some trees ast.parse doesn't return,
    # which _constants_hidden could make under a later Python
    except (SyntaxError, ValueError, SystemError, tokenize.TokenError, RecursionError):
        return source


def _js_parts(root, source):
    """Return an offset-independent tree signature and exact atomic tokens."""
    signature, atoms = [], []
    pending = [(root, False)]
    while pending:
        node, closing = pending.pop()
        if closing:
            signature.append(None)
        elif node.is_missing or node.is_error:
            return None, []
        elif node.child_count == 0 or node.type in _JS_OPAQUE:
            raw = source[node.start_byte:node.end_byte]
            signature.append((node.type, raw))
            if raw:
                atoms.append((node.start_byte, node.end_byte, raw))
        else:
            signature.append(node.type)
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(node.children))
    return signature, atoms


def _js_gap(gap, previous, following):
    # Newlines affect automatic semicolon insertion, return/throw, async,
    # postfix operators, and line comments. Retain a line boundary everywhere
    # one existed; only remove extra blank lines and indentation.
    if any(mark in gap for mark in (b"\n", b"\r", b"\xe2\x80\xa8", b"\xe2\x80\xa9")):
        return b"\n"
    if not gap or previous in _JS_DELIMITERS or following in _JS_DELIMITERS:
        return b""
    return b" "


# Parser.timeout_micros is deprecated in py-tree-sitter 0.25 and warns each
# time it's set, but its replacement, parse()'s progress_callback, is ignored
# for bytes and crashes 0.25.2 with a read callback. Ignored once here, as
# warnings.catch_warnings isn't thread-safe.
warnings.filterwarnings(
    "ignore", message=r"Use the progress_callback in parse\(\)", category=DeprecationWarning,
    module=re.escape(__name__) + r"\Z",
)


class _CPUTime:
    """The time the compacting of a text's code in one language may still take.

    Work is charged the CPU time of the thread that did it. Wall-clock time
    would also charge it for other requests that ran between the readings, as
    a thread can lose the GIL between any two steps of Python code, and before
    and after a parse.
    """

    def __init__(self, seconds):
        self.left = seconds

    def charge(self, work, *args):
        """Return work(*args), taking the CPU time that took from the time left."""
        start = time.thread_time()
        try:
            return work(*args)
        finally:
            self.left -= time.thread_time() - start


class _ParseTime(_CPUTime):
    """The time Tree-sitter may still spend parsing the JavaScript of a text."""

    def parse(self, data):
        """Parse data, or raise ValueError if that takes longer than the time left."""
        micros = int(self.left * 1_000_000)
        if micros <= 0:  # a timeout of 0 means none
            raise ValueError("no JavaScript parse time left")
        # Parser instances are local because requests may run concurrently.
        parser = Parser(_JAVASCRIPT)
        parser.timeout_micros = micros
        try:
            tree = self.charge(parser.parse, data)
        except ValueError:  # what 0.25.2 raises for a timeout
            tree = None
        if tree is None:  # what the binding documents for a timeout
            # The timeout is wall-clock time, so when the OS runs something
            # else, a parse can run out having been charged less than the time
            # left. Running out uses up the time all the same, so only one
            # parse of a text's JavaScript can run out.
            self.left = 0
            raise ValueError("JavaScript parse timed out")
        return tree


def _compress_javascript(source, parse_time):
    data = source.encode("utf-8")
    original = parse_time.parse(data)
    if original.root_node.has_error:
        return source
    signature, atoms = _js_parts(original.root_node, data)
    if signature is None or not atoms:
        return source
    if any(raw == b"toString" for _, _, raw in atoms):
        # Function.toString exposes exact source text. Conservatively preserve
        # any snippet using that property, including aliased prototype calls.
        return source
    parts = []
    end, previous = 0, b""
    for start, next_end, raw in atoms:
        gap = data[end:start]
        # Every byte not covered by a syntax node must be whitespace. Avoid
        # silently dropping unsupported parser content.
        if gap and not gap.decode("utf-8").isspace():
            return source
        parts.extend((_js_gap(gap, previous, raw), raw))
        end, previous = next_end, raw
    tail = data[end:]
    if tail and not tail.decode("utf-8").isspace():
        return source
    parts.append(_js_gap(tail, previous, b""))
    candidate = b"".join(parts)
    if len(candidate) >= len(data):
        return source
    reparsed = parse_time.parse(candidate)
    if reparsed.root_node.has_error:
        return source
    new_signature, _ = _js_parts(reparsed.root_node, candidate)
    return candidate.decode("utf-8") if signature == new_signature else source


def _compress_block(source, language, python_time, parse_time):
    try:
        size = len(source.encode("utf-8"))
        if size > _MAX_CODE_BYTES:
            return source
        if language in {"python", "py"}:
            if size > _MAX_PYTHON_BYTES or python_time.left <= 0:
                return source
            return python_time.charge(_compress_python, source)
        if language in {"javascript", "js"}:
            return _compress_javascript(source, parse_time)
    except (UnicodeError, RecursionError, MemoryError, ValueError):
        # Prompt snippets may be incomplete, malformed, or too deeply nested
        # (Python's parser raises MemoryError when nesting overflows its stack),
        # or take Tree-sitter longer to parse than the time left (ValueError).
        # Compression must not prevent the model from receiving those snippets.
        pass
    return source


def _has_line(code, pattern):
    return any(pattern.fullmatch(line.rstrip("\r\n")) for line in _LINES.findall(code))


def _compress_fenced(lines, indent, language, closing, python_time, parse_time):
    """Compress a fence's content lines as CommonMark reads them.

    CommonMark removes the opening fence's indentation from each content line,
    and a fence in a list item needs it to stay in the item, so it is removed
    before compressing and put back on every line. A nonblank line that does not
    start with that many spaces could end the item, so then nothing is changed.
    Nor is it if, without that indentation, a line of the code or of the
    compressed code matches closing. Compressing removes indentation that kept
    such a line code, and in a list item the line can close the fence already:
    its 3 spaces of indentation count from the item's content, not column 0.
    """
    prefix = " " * indent
    original = "".join(lines)
    if any(line.strip(" \r\n") and not line.startswith(prefix) for line in lines):
        return original
    source = "".join(line[indent:] if line.startswith(prefix) else line.lstrip(" ") for line in lines)
    if _has_line(source, closing):
        return original
    compressed = _compress_block(source, language, python_time, parse_time)
    if compressed == source or _has_line(compressed, closing):
        return original
    return "".join(prefix + line if line.strip("\r\n") else line for line in _LINES.findall(compressed))


def compress_code_blocks(text: str) -> str:
    """Shorten supported fenced blocks, keeping prose and all fences intact.

    Code in an indented fence, such as one in a list item, keeps the fence's
    indentation. Unknown languages, unfinished fences, invalid code, code
    indented less than its fence, code with a line that could close its fence
    before or after compressing, blocks over 256 KB, and Python blocks over
    80 KB or that ast.parse or compile() would take long on (see
    _parses_quickly and _compiles_quickly) pass through unchanged. Python is
    invalid if it doesn't compile, JavaScript only if Tree-sitter can't parse
    it. All the JavaScript blocks of text share 0.5 s of parsing, in the CPU
    time of the thread compressing them, and one that doesn't parse in the
    time left also passes through, as do the JavaScript blocks after it. All
    the Python blocks share another 0.5 s of compacting, counted the same
    way, and the Python blocks after those that used it up pass through. No
    user-provided code is executed.
    """
    # Markdown line boundaries are CR/LF. str.splitlines also splits characters
    # such as vertical tabs that may occur inside a source string literal.
    lines = [line for line in _LINES.findall(text) if line]
    output = []
    index = 0
    python_time = _CPUTime(_PYTHON_SECONDS)
    parse_time = _ParseTime(_JS_PARSE_SECONDS)
    while index < len(lines):
        opening = _OPEN_FENCE.fullmatch(lines[index].rstrip("\r\n"))
        if opening is None or (opening[1][0] == "`" and "`" in opening[2]):
            output.append(lines[index])
            index += 1
            continue
        marker, info = opening.groups()
        closing = re.compile(r"^ {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*$")
        end = index + 1
        while end < len(lines) and closing.fullmatch(lines[end].rstrip("\r\n")) is None:
            end += 1
        if end == len(lines):
            output.extend(lines[index:])
            break
        language = info.strip().split(maxsplit=1)[0].lower() if info.strip() else ""
        indent = len(lines[index]) - len(lines[index].lstrip(" "))
        compressed = _compress_fenced(lines[index + 1:end], indent, language, closing, python_time, parse_time)
        output.extend((lines[index], compressed, lines[end]))
        index = end + 1
    return "".join(output)
