"""Semantic cache: answers saved in Redis, looked up by what a prompt means
rather than its exact words, so "how can I reset my password" finds the
answer stored for "How do I reset my password?".

    lookup(prompt, model, settings)          -> the cached answer, or None
    store(prompt, model, settings, answer)   -> save an answer for next time

Only the question (prompt.text) is embedded and compared. A hit also needs the
same model, system prompt, knowledge-base chunks and `settings` (a string for
anything else that changes the answer, like the compression stages and the
output limit), so a changed document or system prompt never returns an old
answer. Pass the prompt from before compression. Code in ``` blocks is left
out of the embedding and has to be the same exactly, like the chunks, as does
all of the rest if it has more than one line or a number: lines pasted outside
a block (code, a document, an error) can't be told from the question, and the
model puts "at least 10" closer to "at most 10" than most rewordings are.
Otherwise the operators in the rest (symbols, brackets, quote marks, words
like plus) have to be the same, in the same order, as the model barely tells
"(x + y) * z" from "x + y * z" either, and the rest needs as many negations
(not, no, never, n't ...): "is empty" and "is not empty" are as close.
A hit is turned away, too, when it may ask the opposite: when two words trade
places around another ("Is Python faster than Java?" and "Is Java faster than
Python?"), a word only one question has is a word only the other has with
un, in, im, il, ir, non or dis in front ("thread safe" and "thread unsafe"),
or one has more of the word and and fewer of or ("admins and active" and
"admins or active").
What these leave, like a word swapped for its opposite with no shared root
(true and false, faster and slower), a negation or an amount they don't know
(isnt, hardly, a dozen), a comma for a colon ({a: b} and {a, b}) or a modal or
a form of be, do or have swapped for another (must and can, was and is, as
rewordings swap do and can too), is as close as a rewording, and no threshold
tells it apart, so a request opts in to this cache (cache="use" in main.py).
A question over QUESTION_TOKENS without its code blocks is
neither stored nor looked up: pasted text that long outweighs the question in
the embedding, so another question about the same text would match it. A paste
on the question's own line counts as question, and so does `inline code`,
which has to be the same exactly too.
The model doesn't see letter case, accents or spacing either, so a question
that differs from the stored one only in those (an indented line of code, True
vs true) is a miss. So is one with a word that looks like code in another
letter case, after other changes too (tar -C and tar -c, %M and %m, os.Path and
os.path), but plain words are compared without their case, as rewordings change
it (How and how): a bare True for true, or String for string, still hits then.

Needs Redis Stack running (docker compose up -d in this folder). REDIS_URL in
.env points somewhere else; the default is redis://localhost:6379. When Redis
doesn't connect or answer within REDIS_TIMEOUT_SECONDS, lookups and stores
skip it for RETRY_SECONDS, then one tries it again.
In .env: SEMANTIC_CACHE_TTL_SECONDS sets how long entries last from when they're
stored (default 5 hours; hits don't extend it), SEMANTIC_CACHE_DISTANCE_THRESHOLD
how close in meaning a question has to be for a hit (default 0.04),
SEMANTIC_CACHE_ENABLED=false turns it off.

To see what's in the cache, from the project folder:
    uv run python -m cache.semantic list              # newest entries first
    uv run python -m cache.semantic check "question"  # closest entries and their distance
    uv run python -m cache.semantic clear             # delete every entry (asks first)
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from contextlib import contextmanager
from itertools import combinations

from compressor.pipeline import Prompt

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# Cosine distance, about similarity 0.96 and up: the highest in cache.evaluate's
# sweep whose only wrong answers are for opposites no check catches (faster vs
# slower), which no threshold separates from rewordings. Retune with it.
DEFAULT_DISTANCE_THRESHOLD = 0.04
DEFAULT_TTL_SECONDS = 5 * 60 * 60  # entries expire 5 hours after they're stored, unless .env says otherwise
CACHE_NAME = "semantic_cache"  # Redis index name, and the prefix of every key
# Longest question cached, in the model's tokens with its start and end marks.
# The more text around a question, the less another question moves its vector:
# after the same paste, two questions were 0.004 apart at 111 tokens, 0.049 at 74.
QUESTION_TOKENS = 64
# Longest wait for Redis to connect or answer. redis-py's default, 5 s, held up
# every request on a Redis that accepted connections but didn't answer (paused,
# or its host frozen). A ?socket_timeout= in REDIS_URL sets another.
REDIS_TIMEOUT_SECONDS = 1
RETRY_SECONDS = 30  # how long lookups and stores skip a Redis that didn't connect or answer in time

# A ``` code block: from a line that starts with ``` to the line that closes
# it, or to the end of the text.
_CODE_BLOCK = re.compile(r"^[ \t]*(`{3,})[^`\n]*$.*?(?:^[ \t]*\1`*[ \t\r]*$|\Z)", re.MULTILINE | re.DOTALL)
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", re.DOTALL)
_OPERATORS = re.compile(
    r"[-+*/%^=<>!&|~()\[\]{}×÷±·¬∀-⋿]"  # ∀-⋿: Unicode's math operators (≤ ≥ ∈ ...)
    r"|:(?!\s|$)"  # a colon with no space after it (x[:n] vs x[::n])
    r"|(?<!\w)['\"‘’“”]|['\"‘’“”](?!\w)"  # a quote mark, but not an apostrophe in a word (don't)
    r"|\b(?:plus|minus|times|multiplied|divided|modulo|squared|cubed)\b",
    re.IGNORECASE,
)
_STRAIGHT_QUOTES = str.maketrans("‘’“”", "''\"\"")  # a curly quote counts as the straight one
_NUMBER_WORDS = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million"
    r"|billion)\b",
    re.IGNORECASE,
)
_NEGATIONS = re.compile(
    r"\b(?:not|no|never|none|nothing|nobody|nowhere|neither|nor|without|cannot|non)\b|n['’]t\b", re.IGNORECASE
)
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_WORD_ENDS = ".,;:!?'\"‘’“”"  # sentence punctuation and quote marks, left out of _code_words()
_POSSESSIVE = re.compile(r"['’]s$", re.IGNORECASE)  # the 's of os.Path's, left out too
# A symbol other than (, [ and {, then a letter: -C, +x, \d, %m, $HOME,
# @Override, _private. Only ASCII ones, as ¿ and « start words of prose.
_SIGIL = re.compile(r"[-+\\%$@#&*~/^=<>|`_][^\W\d_]")
# Words that rewordings move ("Is it ...?" and "It is ..."), so they don't count
# as swapped (but a and i do with another word of one letter: see _free()):
# articles, forms of be, do and have, modals, wh-words, pronouns, and this,
# that, these, those, there and here.
FREE_WORDS = frozenset(
    "a an the be am is are was were been being do does did done doing have has had having "
    "can could may might must shall should will would what which who whom whose when where why how "
    "i me my mine myself you your yours yourself yourselves he him his himself she her hers herself "
    "it its itself we us our ours ourselves they them their theirs themselves "
    "this that these those there here".split()
)
NEGATIVE_PREFIXES = ("un", "in", "im", "il", "ir", "non", "dis")

_cache = None
_vectorizer = None  # kept apart from _cache, so a failed Redis connection doesn't reload the model
_retry_at = 0.0  # time.monotonic() until which lookups and stores skip Redis, 0 while it answers
_retry_lock = threading.Lock()  # requests run in several threads


def _redis_url():
    return os.environ.get("REDIS_URL", "redis://localhost:6379")


def _timeouts():
    return {"socket_timeout": REDIS_TIMEOUT_SECONDS, "socket_connect_timeout": REDIS_TIMEOUT_SECONDS}


def _unreachable(exc):
    """Whether `exc` comes from Redis not connecting or not answering in time.
    redisvl raises its own errors from redis-py's."""
    import redis

    while exc is not None:
        if isinstance(exc, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _skip_redis():
    """Whether lookups and stores skip Redis now: for RETRY_SECONDS after it
    didn't connect or answer in time. Then one call tries it again, and the
    others go on skipping it until that one is done."""
    global _retry_at
    with _retry_lock:
        now = time.monotonic()
        if now < _retry_at:
            return True
        if _retry_at:
            _retry_at = now + RETRY_SECONDS
        return False


@contextmanager
def _using_redis():
    """Around each use of Redis, for _skip_redis(): skipping starts if Redis
    didn't connect or answer in time, and ends on anything else."""
    global _retry_at
    retry_at = 0.0
    try:
        yield
    except Exception as exc:
        if _unreachable(exc):
            retry_at = time.monotonic() + RETRY_SECONDS
        raise
    finally:
        with _retry_lock:
            _retry_at = retry_at


# The two settings below are read after main.py loads .env: the threshold when
# the cache is made, the TTL at each store. warm_up() checks both at startup.


def _ttl_seconds():
    """SEMANTIC_CACHE_TTL_SECONDS from .env: how long an entry lasts from when
    it's stored. Hits don't extend it. Only affects entries stored from then on."""
    text = os.environ.get("SEMANTIC_CACHE_TTL_SECONDS", str(DEFAULT_TTL_SECONDS))
    try:
        ttl = int(text)
    except ValueError:
        ttl = None
    if ttl is None or ttl <= 0:
        raise ValueError(f"SEMANTIC_CACHE_TTL_SECONDS must be a whole number of seconds, 1 or more, not {text!r}")
    return ttl


def _distance_threshold():
    """SEMANTIC_CACHE_DISTANCE_THRESHOLD from .env: 0 only matches the same
    meaning exactly, higher allows looser matches (cosine distance, 0 to 2)."""
    text = os.environ.get("SEMANTIC_CACHE_DISTANCE_THRESHOLD", str(DEFAULT_DISTANCE_THRESHOLD))
    try:
        threshold = float(text)
    except ValueError:
        threshold = None
    if threshold is None or not 0 <= threshold <= 2:  # (not <= turns away NaN too)
        raise ValueError(f"SEMANTIC_CACHE_DISTANCE_THRESHOLD must be a number from 0 to 2, not {text!r}")
    return threshold


def _get_vectorizer():
    """The embedding model, loaded on first use (a few seconds)."""
    global _vectorizer
    if _vectorizer is None:
        from redisvl.utils.vectorize import HFTextVectorizer

        _vectorizer = HFTextVectorizer(EMBEDDING_MODEL)
    return _vectorizer


def _get_cache():
    """The SemanticCache, made on first use, so importing this file doesn't
    need Redis running or load the embedding model."""
    global _cache
    if _cache is None:
        from redisvl.extensions.cache.llm import SemanticCache

        _cache = SemanticCache(
            name=CACHE_NAME,
            redis_url=_redis_url(),
            connection_kwargs=_timeouts(),
            distance_threshold=_distance_threshold(),
            ttl=None,  # store() gives each entry its own: redisvl renews this one on every hit
            vectorizer=_get_vectorizer(),
            filterable_fields=[{"name": "scope", "type": "tag"}],
        )
    return _cache


def warm_up() -> None:
    """Load the model and connect to Redis now, so the first request doesn't
    wait for it. Raises if Redis can't be reached (the model stays loaded),
    and lookups and stores then skip Redis for RETRY_SECONDS before trying again.
    A bad setting raises SystemExit instead: main.py's startup goes on without
    the cache after an Exception, as Redis may come up later, but a bad setting
    stays bad and every lookup and store would fail."""
    try:
        _ttl_seconds()
        _distance_threshold()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    _get_vectorizer().embed("warm up")  # the first embedding is slower than the rest
    with _using_redis():
        _get_cache()


def _question(prompt: Prompt) -> str:
    """What the model embeds: prompt.text without its code blocks."""
    return " ".join(_CODE_BLOCK.sub(" ", prompt.text).split())


def _has_number(text):
    """Whether `text` has a number: a digit or any other character Unicode counts
    as a number (½, ², ①, and CJK numerals such as 一 and 十), or a number word
    (zero to twenty, the tens, hundred, thousand, million, billion)."""
    return any(char.isnumeric() for char in text) or _NUMBER_WORDS.search(text) is not None


def _exact(text):
    """What of `text` a hit needs the same, apart from its meaning: its code
    blocks letter for letter, and the rest too if it has more than one line or
    a number, also in `inline code`. Lines outside a block may be pasted (code,
    a document, an error), which the cache can't tell from the question, and a
    shared paste outweighs the question; and the model barely sees what
    changes around a number ("Should the limit be at least 10?" and "... at
    most 10?" are 0.017 apart, the same with ten 0.018). Otherwise its `inline
    code` letter for letter, the operators in the rest, in the same order:
    symbols, brackets, quote marks other than an apostrophe in a word (a
    curly one counts as the straight one), a colon with no space after it and
    the words plus, minus, times, multiplied, divided, modulo, squared and
    cubed, which the model barely tells apart either ("(x + y) * z" and "x +
    y * z" are 0.028 apart, "d[key]" and "d(key)" 0.012, "print('x')" and
    "print(x)" 0.009), and how many negations the rest has (not, no, never,
    n't ...), as "a list is empty" and "a list is not empty" are 0.020 apart.
    Word order and prefixes are left to _opposite(). Any character Unicode
    counts as a number makes the rest exact (², ①, and CJK numerals such as 一
    and 十), so many Chinese questions are only matched exactly: 一 (one) is in
    many words, like 一个 (a)."""
    blocks = [match.group() for match in _CODE_BLOCK.finditer(text)]
    rest = _CODE_BLOCK.sub(" ", text)
    prose = _INLINE_CODE.sub(" ", rest)
    lines = [line for line in rest.splitlines() if line.strip()]
    if len(lines) > 1 or _has_number(rest):
        return [blocks, rest]
    inline = [match.group() for match in _INLINE_CODE.finditer(rest)]
    operators = [operator.casefold().translate(_STRAIGHT_QUOTES) for operator in _OPERATORS.findall(prose)]
    return [blocks, inline, operators, len(_NEGATIONS.findall(prose))]


def _words(text):
    words = [word.casefold() for word in _WORD.findall(text)]
    return ["a" if word == "an" else word for word in words]  # "an int a float" swaps to "a float an int"


def _free(first, second):
    """Whether two words may trade places, as rewordings move them: when one is
    in FREE_WORDS, but not when both are one letter long, as those are names
    (a and b, i and j)."""
    return (first in FREE_WORDS or second in FREE_WORDS) and not len(first) == len(second) == 1


def _opposite(asked, question):
    """Whether `question` may ask the opposite of `asked`, which the model puts
    as close as a rewording: two words trade places around another ("Is Python
    faster than Java?" and "Is Java faster than Python?" are 0.005 apart,
    "convert a dict to a JSON string" and "a JSON string to a dict" 0.009, "Is
    a dict a mapping?" and "Is a mapping a dict?" 0.006, a and an alike), or a
    word only one has is a word only the other has with un, in, im, il, ir,
    non or dis in front ("Is FastAPI thread safe?" and "... thread unsafe?"
    0.030, "possible" and "impossible" 0.016). Only words each has once can
    trade places, and of FREE_WORDS only a and i, with another word of one
    letter, as those are names ("Is a greater than b?" and "Is b greater than
    a?" 0.015, "Should i be less than j in this loop?" and "... j be less than
    i ...?" 0.026): around a word each has once that stays between them, or
    with the same words between them. A phrase moved to the front has no word
    that stays between it and the words it passes, so "In Python, how do I
    reverse a list?" still finds "How do I reverse a list in Python?".
    It may ask the opposite, too, when one has more of the word and and fewer of
    the word or than the other ("In SQL, how do I select users who are admins
    and active?" and "... admins or active?" are 0.002 apart, "What does True
    and False return in Python?" and "... True or False ...?" 0.018). Only ands
    added or dropped, or only ors, aren't turned away, as rewordings do that
    ("How do I sort and dedupe a list?" and "How do I dedupe a sorted list?",
    0.035). A choice reworded with and for or is turned away too, though it
    asks the same ("Should I use tabs or spaces in Python?" and "Tabs and
    spaces in Python: which should I use?", 0.020)."""
    words_a, words_b = _words(asked), _words(question)
    count_a, count_b = Counter(words_a), Counter(words_b)
    if (count_a["and"] - count_b["and"]) * (count_a["or"] - count_b["or"]) < 0:  # more ands and fewer ors
        return True
    once = [word for word in words_a if count_a[word] == count_b[word] == 1]  # in the order of `asked`
    place = {word: words_b.index(word) for word in once}  # where each is in `question`
    for i, first in enumerate(once):
        for j in range(i + 1, len(once)):
            second = once[j]
            if _free(first, second) or place[first] < place[second]:
                continue
            if any(place[second] < place[word] < place[first] for word in once[i + 1 : j]):
                return True
    # Around words they have more than once (the a of "a dict a mapping"), which the
    # loop above can't place, two words trade places when the words between are the same
    movable = [i for i, word in enumerate(words_a) if word in place]
    for i, j in combinations(movable, 2):
        if (
            j > i + 1
            and not _free(words_a[i], words_a[j])
            and words_b[place[words_a[j]] + 1 : place[words_a[i]]] == words_a[i + 1 : j]
        ):
            return True
    only_a, only_b = set(words_a) - set(words_b), set(words_b) - set(words_a)
    return any(prefix + word in only_b for word in only_a for prefix in NEGATIVE_PREFIXES) or any(
        prefix + word in only_a for word in only_b for prefix in NEGATIVE_PREFIXES
    )


def _code_words(text):
    """The words of `text` that look like code, by their casefolded form, each
    with the letter cases `text` writes it in. A word is what's between spaces,
    less the sentence punctuation and quote marks at its ends (not brackets)
    and an 's (os.Path's), and it looks like code when it starts with a symbol
    other than (, [ or { and then a letter (see _SIGIL: -C, +x, %m, $HOME,
    @Override) or has a character other than a letter, a digit or an
    apostrophe inside it (--help, print(True), os.Path, my_Var, String[]). A
    symbol only at its end doesn't count, as C# and c# are the same language,
    though a* and A* in a regex aren't."""
    words = {}
    for piece in text.split():
        word = _POSSESSIVE.sub("", piece.strip(_WORD_ENDS))
        if _SIGIL.match(word) or any(not char.isalnum() and char not in "'’" for char in word[1:-1]):
            words.setdefault(word.casefold(), set()).add(word)
    return words


def _other_case(asked, question):
    """Whether a word that looks like code (see _code_words()) is in both
    questions, but in a letter case only one of them writes it in. In code the
    case can change the answer (tar -C and -c, git log -S and -s, %M and %m),
    the model doesn't see it, and lookup() checks the tokens only for questions
    that differ in nothing else: "What does tar -C do?" and "What does tar -c
    do", with no question mark, are 0.004 apart, "What does %M mean in
    strftime?" and "What does %m mean in strftime" 0.002, "What does
    print(True) print in Python?" and "In Python, what does print(true)
    output?" 0.021, "What does grep -i do?" and "What does the grep -I option
    do?" 0.039. A question with both forms ("tar -C and tar -c") still finds
    one with the same two, in any order. A rewording that writes such a word in
    another case misses, a word with a hyphen in prose too ("What are the
    built-in functions in Python?" and "Built-in functions in Python: what are
    they?", 0.022). Plain words are left out, as rewordings change their case
    (How and how, a word moved to the front), so a bare True for true still
    hits after another change ("Is True a keyword in Python?" and "In Python,
    is true a keyword?", 0.004)."""
    words_a, words_b = _code_words(asked), _code_words(question)
    return any(words_a[word] != words_b[word] for word in words_a.keys() & words_b.keys())


def _tokens(text):
    """The token ids the embedding model reads for `text`, its start and end
    marks included, up to one more than QUESTION_TOKENS."""
    model = _get_vectorizer()._client  # the SentenceTransformer that embeds for redisvl
    return model.tokenizer(text, truncation=True, max_length=QUESTION_TOKENS + 1)["input_ids"]


def _too_long(question):
    """Whether `question` is over QUESTION_TOKENS. In a longer one the question
    is a small part of what's embedded (a pasted text, then a question about
    it), so another question after the same text, or the same question after
    an edited one, would match it."""
    return len(_tokens(question)) > QUESTION_TOKENS


def _scope(prompt: Prompt, model: str, settings: str = "") -> str:
    """Hash of everything but the question's meaning that changes the answer."""
    chunks = [[c.source, c.text] for c in prompt.context]
    parts = [model, settings, prompt.system or "", chunks, _exact(prompt.text)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _check(**query):
    """The cache's check(**query). If Redis lost the search index, it is made
    again first: Redis keeps nothing on disk, so restarting it drops the index,
    and only making the cache object (once per process) makes it."""
    from redisvl.exceptions import RedisSearchError

    cache = _get_cache()
    try:
        return cache.check(**query)
    except RedisSearchError as exc:
        if _unreachable(exc) or cache.index.exists():  # (asking a Redis that didn't answer would wait again)
            raise
        cache.index.create()  # also indexes the entries stored since
        return cache.check(**query)


def lookup(prompt: Prompt, model: str, settings: str = "") -> str | None:
    """The answer stored for a prompt that means the same, or None."""
    from redisvl.query.filter import Tag

    question = _question(prompt)
    if not question or _too_long(question):  # (no question: nothing but code blocks)
        return None
    if _skip_redis():
        return None
    with _using_redis():
        hits = _check(
            prompt=question,
            filter_expression=Tag("scope") == _scope(prompt, model, settings),
            num_results=5,  # variants the model reads the same are all as close, in any order
        )
    for hit in hits:
        if hit["prompt"] == prompt.text:  # asked before in these very words
            return hit["response"]
    if not hits:
        return None
    asked = _question(Prompt(hits[0]["prompt"]))  # the closest stored question, as embedded
    if _tokens(asked) == _tokens(question):
        # The model reads them the same, so they differ only in letter case, accents
        # or spacing, which it can't see, and these can change the answer
        # (indented code, True vs true).
        return None
    if _opposite(asked, question) or _other_case(asked, question):
        return None
    return hits[0]["response"]


def store(prompt: Prompt, model: str, settings: str, answer: str) -> None:
    """Save `answer` for `prompt`. Only store successful replies."""
    question = _question(prompt)
    if not question or _too_long(question):
        return
    if _skip_redis():
        return
    with _using_redis():
        _get_cache().store(
            prompt=prompt.text,  # as asked, so a lookup can tell it from the same words spaced or cased otherwise
            vector=_get_vectorizer().embed(question),
            response=answer,
            filters={"scope": _scope(prompt, model, settings)},
            ttl=_ttl_seconds(),
        )


# ---------------------------------------------------------------- command line


def _short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _ago(seconds):
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{seconds // size:.0f}{unit}"
    return f"{seconds:.0f}s"


def list_entries(limit=None):
    """Every entry as a dict (prompt, response, scope, inserted_at, ttl, key), newest first.
    Reads Redis directly, so it doesn't load the embedding model."""
    import redis

    client = redis.Redis.from_url(_redis_url(), decode_responses=True, **_timeouts())
    entries = []
    for key in client.scan_iter(f"{CACHE_NAME}:*"):
        prompt, response, scope, inserted_at = client.hmget(key, "prompt", "response", "scope", "inserted_at")
        if prompt is None:  # not a cache entry
            continue
        entries.append({
            "key": key,
            "prompt": prompt,
            "response": response,
            "scope": scope,
            "inserted_at": float(inserted_at or 0),
            "ttl": client.ttl(key),
        })
    entries.sort(key=lambda entry: entry["inserted_at"], reverse=True)
    return entries[:limit]


def _cli_list(args):
    entries = list_entries(args.limit)
    if not entries:
        print("The cache is empty.")
        return
    now = time.time()
    print(f"{'age':>5} {'expires':>8}  {'scope':<8}  {'prompt':<50}  response")
    for entry in entries:
        expires = _ago(entry["ttl"]) if entry["ttl"] >= 0 else "never"
        print(
            f"{_ago(now - entry['inserted_at']):>5} {expires:>8}  {(entry['scope'] or '')[:8]:<8}  "
            f"{_short(entry['prompt'], 50):<50}  {_short(entry['response'], 60)}"
        )
    print(
        f"\n{len(entries)} entr{'y' if len(entries) == 1 else 'ies'} shown. "
        "Same scope = same model, settings, system prompt, chunks, code, operators and number of negations "
        "(and all the text, if it has more than one line or a number)."
    )


def _cli_check(args):
    question = _question(Prompt(args.question))  # what a lookup compares
    if not question:
        print("There is no question to compare, only code blocks.")
        return
    hits = _get_cache().check(prompt=question, num_results=args.limit, distance_threshold=2.0)
    if not hits:
        print("The cache is empty.")
        return
    threshold = _distance_threshold()
    print(
        f"Closest entries to {question!r} (a hit needs distance <= {threshold}, the same scope, "
        "no two words swapped, no word with a negative prefix, no and for or, and code in the same letter case):\n"
    )
    print(f"{'distance':>8}  {'':<6}  {'scope':<8}  {'prompt':<50}  response")
    for hit in hits:
        distance = float(hit["vector_distance"])
        mark = "close" if distance <= threshold else ""
        print(
            f"{distance:>8.3f}  {mark:<6}  {hit.get('scope', '')[:8]:<8}  "
            f"{_short(hit['prompt'], 50):<50}  {_short(hit['response'], 60)}"
        )


def _cli_clear(args):
    count = len(list_entries())
    if not count:
        print("The cache is already empty.")
        return
    if not args.yes and input(f"Delete all {count} cache entries? [y/N] ").strip().lower() != "y":
        print("Nothing deleted.")
        return
    _get_cache().clear()
    print(f"Deleted {count} entries.")


def _limit(text):
    """argparse type for --limit. 0 would show nothing while the cache has
    entries, and a negative number hide the oldest ones (list) or fail in Redis (check)."""
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"expected a whole number, 1 or more, got {text!r}")
    return int(text)


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Look at or empty the semantic cache in Redis.")
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="show the cached entries, newest first")
    list_parser.add_argument("--limit", type=_limit, help="show at most this many")
    list_parser.set_defaults(run=_cli_list)
    check_parser = commands.add_parser("check", help="show the entries closest in meaning to a question")
    check_parser.add_argument("question")
    check_parser.add_argument("--limit", type=_limit, default=5, help="how many to show (default 5)")
    check_parser.set_defaults(run=_cli_check)
    clear_parser = commands.add_parser("clear", help="delete every entry")
    clear_parser.add_argument("--yes", action="store_true", help="don't ask first")
    clear_parser.set_defaults(run=_cli_clear)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # REDIS_URL and HF_HUB_OFFLINE from .env
    cli()
