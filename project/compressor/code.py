"""Conservative, parser-checked compression of fenced Python and JavaScript.

Only structural whitespace is shortened. Comments, docstrings, strings, regexes,
and template literals can carry information needed to answer the prompt, so they
are retained, and each comment stays next to the code it describes. A candidate
is accepted only if its syntax and literal tokens are unchanged and it is
shorter. This preserves syntax, not source coordinates or source-reflection
results (for example JavaScript Function.toString()).
"""

import ast
import io
import re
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
# (see _ParseTime); valid code at the size cap takes under 0.1 s.
_JS_PARSE_SECONDS = 0.5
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


def _compress_python(source):
    try:
        original = ast.parse(source, _PYTHON_FILENAME, type_comments=True)
        # ast.parse alone also accepts incomplete executable contexts such as
        # a top-level return. Compiling checks them without executing anything.
        compile(original, _PYTHON_FILENAME, "exec")
        original_tokens = _python_tokens(source)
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
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError):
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


class _ParseTime:
    """The time Tree-sitter may still spend parsing the JavaScript of a text.

    A parse is charged the CPU time of the thread that ran it. Wall-clock time
    would also charge it for other requests that ran between the readings, as
    a thread can lose the GIL before and after the parse.
    """

    def __init__(self, seconds):
        self.left = seconds

    def parse(self, data):
        """Parse data, or raise ValueError if that takes longer than the time left."""
        micros = int(self.left * 1_000_000)
        if micros <= 0:  # a timeout of 0 means none
            raise ValueError("no JavaScript parse time left")
        # Parser instances are local because requests may run concurrently.
        parser = Parser(_JAVASCRIPT)
        parser.timeout_micros = micros
        start = time.thread_time()
        try:
            tree = parser.parse(data)
        except ValueError:  # what 0.25.2 raises for a timeout
            tree = None
        finally:
            self.left -= time.thread_time() - start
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


def _compress_block(source, language, parse_time):
    try:
        if len(source.encode("utf-8")) > _MAX_CODE_BYTES:
            return source
        if language in {"python", "py"}:
            return _compress_python(source)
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


def _compress_fenced(lines, indent, language, closing, parse_time):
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
    compressed = _compress_block(source, language, parse_time)
    if compressed == source or _has_line(compressed, closing):
        return original
    return "".join(prefix + line if line.strip("\r\n") else line for line in _LINES.findall(compressed))


def compress_code_blocks(text: str) -> str:
    """Shorten supported fenced blocks, keeping prose and all fences intact.

    Code in an indented fence, such as one in a list item, keeps the fence's
    indentation. Unknown languages, unfinished fences, invalid code, code
    indented less than its fence, code with a line that could close its fence
    before or after compressing, and blocks over 256 KB pass through
    unchanged. Python is invalid if it doesn't compile, JavaScript only if
    Tree-sitter can't parse it. All the JavaScript blocks of text share 0.5 s
    of parsing, in the CPU time of the thread compressing them, and one that
    doesn't parse in the time left also passes through, as do the JavaScript
    blocks after it. No user-provided code is executed.
    """
    # Markdown line boundaries are CR/LF. str.splitlines also splits characters
    # such as vertical tabs that may occur inside a source string literal.
    lines = [line for line in _LINES.findall(text) if line]
    output = []
    index = 0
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
        output.extend((lines[index], _compress_fenced(lines[index + 1:end], indent, language, closing, parse_time),
                       lines[end]))
        index = end + 1
    return "".join(output)
