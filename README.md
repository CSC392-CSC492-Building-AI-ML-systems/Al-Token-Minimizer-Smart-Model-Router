# AI TOKEN MINIMIZER / COMPRESSION PROXY

This project reduces model usage in four ways: compact code in input prompts,
encourage concise complete answers, reuse exact answers when requested, and
reuse answers to questions that mean the same (semantic cache, needs Redis).
It currently proxies one Gemini model, gemini-3.5-flash. Model selection/routing
and verified dollar pricing are not implemented yet.

## DEPENDENCIES
1. uv (required).

   ```
   macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
   Windows (PowerShell): powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Docker Desktop (optional, needed for the semantic cache): https://www.docker.com/products/docker-desktop/. Open it before step 2.
3. A Gemini API key: use the key we posted in the Discord channel, or get your own for free at https://aistudio.google.com/apikey. The first time you run start.py, it asks you to paste the key into the terminal. Nothing shows while you paste, like a password prompt; press Enter. The key is saved to project/.env, so it only asks once.

## QUICK START (TAs: see TA_GUIDE.md for setup and a feature walkthrough)

    cd project
    uv run python start.py 

start.py asks for your Gemini API key, starts Redis in Docker, builds the KB
index, then starts the server and the UI. The manual steps are below.

From the project folder, install dependencies and start the server:

    uv sync --locked
    cp .env.example .env
    # Put your Gemini API key in .env, which is gitignored.
    docker compose up -d     # Redis for the semantic cache, see REDIS (DOCKER) below
    uv run --frozen fastapi dev

Redis is optional: without it the server still works, just without the
semantic cache (startup logs "Semantic cache not ready"). Requests skip Redis
for 30 s after it doesn't connect or answer within 1 s, then one tries it
again, so a Redis started later is used without restarting the server.

A setting the server checks and refuses, e.g. no GEMINI_API_KEY or
GEMINI_TIMEOUT_SECONDS=5, stops it at startup with the error, with any number
of workers (uvicorn main:app --workers 4 too). A key or model name Gemini
doesn't accept is only found out by the first request, and a REDIS_URL that
doesn't work leaves the server without the semantic cache, as above.

Interactive API documentation: http://127.0.0.1:8000/docs
If a machine's uv configuration redirects PyPI, use UV_NO_CONFIG=1 and
--default-index https://pypi.org/simple for dependency installation.

## HOW THE CODE FITS TOGETHER

    ask.py / HTTP caller
      -> main.py: validate request, add knowledge-base chunks if asked
         (kb/retrieve.py), check optional exact-match cache,
         then the semantic cache (cache/semantic.py, Redis)
      -> compressor/pipeline.py: ordered stages selected directly or by preset
      -> compressor/compressor_service.py: count original and transformed input
      -> Gemini interactions.create
      -> gemini_parse.py: parse response and classify failures
      -> db.py: one metadata-only SQLite telemetry row per accepted request
      -> ui.py: a more user friendly interface

response_cache.py holds bounded, expiring answers in process memory.
benchmark/ runs the same POST /ask path with isolated telemetry and cache state.
model_data/ contains the tokenizer and a pricing abstraction. Its pricing
formulas are placeholders; the service leaves uncached cost_usd unknown.
compressor/compressor.py is an older unused placeholder; pipeline.py is the
active extension point. log_setup.py handles metadata-only application logs.

# ASK API AND CLI

POST http://127.0.0.1:8000/ask with JSON:

    {"prompt": "Explain this code: ...", "system": "Optional caller instruction",
     "compression": "full", "cache": "use"}

Alternatively send "stages": ["code", "concise"] in place of "compression".
The stage list runs in order; an explicit [] disables compression. A stage can
be named only once (the code stage's time limits are for one run), here and in
ask.py's --stages. The two configuration fields are mutually exclusive.
Omitting both uses the server default.

Returns text, request_id, cache_status, and over_limit (see SOFT OUTPUT LIMIT). On upstream errors, POST returns
an HTTP error and detail containing status and request_id. A Gemini call that
takes longer than GEMINI_TIMEOUT_SECONDS (default 120; at least 10, as Gemini refuses
a shorter deadline, and at most 86400, a day) fails with 504 and status
timeout, instead of waiting forever on a dead connection. A Gemini call that
fails isn't retried, so its error comes back at once and the client can try
again. One request makes up to five calls in a row (up to four token counts,
then the reply), each with that limit. A reply Gemini didn't
finish, or one that lists errors, is marked not_completed in telemetry and never
cached; POST fails it with 502 and status not_completed instead of returning the
partial text, while GET still returns whatever text came back.
An empty prompt, text that isn't valid Unicode (e.g. a JSON "\udce9" escape on its
own), and invalid request settings return 422 before provider calls. The same
escape in a reply is kept as U+FFFD (the replacement character), so the answer
is still sent and its telemetry row saved.
GET /ask?prompt=... remains compatible, uses the configured default compression,
and bypasses the response cache. Prefer POST to keep prompts out of URLs.

    uv run --frozen python ask.py --compression full --cache use "Explain this"
    cat snippet.txt | uv run --frozen python ask.py --compression code
    cat snippet.txt | uv run --frozen python ask.py --stages code concise
    uv run --frozen python ask.py --kb "How do I make a query parameter optional?"
    uv run --frozen python ask.py --kb-strategy sliding "How do I make a query parameter optional?"
    uv run --frozen python ask.py --usage

ask.py waits long enough to get the 504 when Gemini times out: one request can make
five Gemini calls in a row (token counts, then the reply), so it allows 5 x
GEMINI_TIMEOUT_SECONDS plus a minute, reading the setting from the environment or
.env as the server does. The UI's request timeout starts at the same value, and goes
up to that wait for the longest GEMINI_TIMEOUT_SECONDS, 432060 seconds.

## COMPRESSION LEVELS (CSC-14, CSC-16, CSC-17)

    none   Unchanged user and system prompts. Default and benchmark baseline.
    light  Add a concise-answer system instruction.
    code   Compact fenced Python and JavaScript structural whitespace.
    full   Run code compression, then concise-answer guidance.

COMPRESSION_LEVEL in .env chooses the server default. Each POST can override it.
These levels are presets for the native ordered-stage API. Stages live in
compressor/stages/ and register with @stage; new stage modules are loaded
automatically. The passthrough example remains available. Prompt.render() retains
knowledge-base chunks and their sources when internal callers supply context.
The registry, preset definitions, and version live in compressor/pipeline.py.
Bump PIPELINE_VERSION when stage behavior changes. The version, effective stages,
and concise instruction are included in cache identity and benchmark metadata.
Telemetry stores the effective stage label, such as code+concise, for either
request form. Equivalent presets and explicit stage lists can share cached answers.

The concise instruction requests the shortest complete answer while retaining
facts, caveats, requested detail, code, and formatting. Caller system instructions
are retained verbatim after this default guidance. There is no arbitrary output
length cap. This adds input tokens and aims to reduce output tokens, so assess
both total usage and quality against the none baseline.

Code compression recognizes python/py/javascript/js fences using backticks or
tildes. It preserves prose, comments, docstrings, strings, regexes, and template
literals. Python uses ast/tokenize; JavaScript uses Tree-sitter. A rewrite must
be shorter and preserve the parsed structure and literal tokens. Unknown
languages, invalid/incomplete code, blocks over 256 KB, Python blocks over
80 KB or with code that would take long to parse or compile (over 3,000
functions, classes, lambdas and comprehensions, any nested over 20 deep or
seeing over 1,000 names from the scopes around it, a call, class or class
pattern with over 1,000 keywords, match patterns with over 1,000 values and keys
in all, before Python 3.12 an f-string with over 1,000 braces, or finally blocks
or match patterns it would write the code of many times over), and
code that can't be compacted in time pass through unchanged. The user text gets
0.5 s of JavaScript parsing in all, and so does each knowledge-base chunk: some
invalid code would take Tree-sitter minutes, and other requests wait while it
parses. That is CPU time of the thread doing the request, which other requests
running meanwhile don't use up, and a parse that runs out of time ends the
parsing of that text's JavaScript. Python gets another 0.5 s, counted the same
way, and the Python blocks after it is used up pass through. Compiling Python
holds up other requests too and can't be stopped part way, so a block started
in time runs to the end: within the Python limits the slowest code found takes
about 0.6 s, and past them some takes seconds and gigabytes of memory.
Python is checked by compiling it (nothing is run) without the constants that
can't make it invalid, some of which would make compiling take seconds;
JavaScript only by Tree-sitter's grammar: errors that only an engine reports,
such as await outside an async function, are not detected, and such code is
compacted.
Comments stay next to the code they describe: a Python statement that contains
one keeps its line breaks, and a comment on its own line stays in the block it
is indented to.
Code in an indented fence, such as one in a list item, keeps that indentation;
code indented less than its fence passes through unchanged. So does code that
has, or once compacted would have, a line CommonMark could read as its closing
fence, such as ~~~ indented 4 spaces.
Tool directives are treated conservatively. Source coordinates and source
reflection are not preserved by whitespace compression; use none for tasks that
depend on exact source layout. No prompt code is executed by the compressor.

Counts include both user and system text. Identical text is counted once per
request and reused. These are sums of content token counts, not a claim about
provider framing overhead. Gemini-reported usage is stored separately. A negative
input-token saving is valid when concise guidance adds more input than code saves.
If code compaction increases the actual model token count, the service restores
the original user text while retaining any selected concise-answer guidance.

## KNOWLEDGE BASE

Optional, off by default. With "kb": true (ask.py --kb) the 3 chunks of the
FastAPI tutorial pages in kb/corpus/ closest to the prompt are put before it,
each labelled with its page and position, e.g. [tutorial-body.md#3]. The
default chunking strategy is semantic; "kb_strategy": "token" or "sliding"
(ask.py --kb-strategy token) picks another one and turns the KB on too. The
response and the telemetry row say which strategy was used (kb_strategy), and
latency_kb_ms is the time retrieval took. The chunks are part of the prompt, so
they're counted in input_tokens_raw and are part of both caches' identity.

The index isn't committed. Build it once, and again after changing kb/corpus/
(the server logs a warning when an index is out of date, and switches to a new
one without a restart):

    uv run python -m kb.embed --strategy all

Adding pages: the Knowledge Hub tab in the UI (ui.py) uploads or pastes
Markdown/text pages, lists them, removes added ones and searches the index.
Added pages are saved to kb/user_corpus/ (gitignored; built-in pages in
kb/corpus/ are read-only there), and the index is rebuilt in the background
(about 20 seconds) and swapped in, so /ask uses it without a restart, in every
server worker. The same actions are API endpoints (kb/manage.py does the work):

    GET    /kb/pages            pages and index status
    POST   /kb/pages            {"name": ..., "text": ...}, adds or replaces a page
    DELETE /kb/pages/{name}     removes an added page
    POST   /kb/rebuild          rebuilds the index without changing pages
    GET    /kb/status           "ready", "rebuilding" or "error", and up_to_date
    GET    /kb/search?q=...&k=3 the chunks /ask would add, without calling Gemini

Pages are chunked as Markdown: a code block, from a line starting with ``` (and
no other ` on it) or ~~~ to a line of only the same character (at least as
many), keeps its blank lines and line breaks, and is split between lines only
when it's longer than a chunk, each piece keeping its fences. A ``` block
that's never closed runs to the end of the page; a ~~~ line that's never closed
is text. So in a text page, what's between two lines of ~ (separators or
heading underlines) is read as code, as Markdown reads it. Headings (lines of
their own starting with #) go in front of the text after them, as many as fit
in a quarter of a chunk (a longer one is text), so a page of only headings,
like a contents page, is split between headings.

The first KB request after the server starts loads the embedding model, a few
seconds. Other commands, from the project folder:

    uv run python -m kb.load          pages and their hashes
    uv run python -m kb.chunk         chunk counts and sizes for each strategy
    uv run python -m kb.retrieve "question" [--strategy token] [-k 5]
    uv run python -m kb.evaluate      compare the strategies on the test questions
    uv run python -m kb.inline_code   pull code examples into new pages (needs internet)

kb.evaluate has 27 test questions, each labelled with the page and a phrase
that answers it. On them, semantic found the answer in the top 3 most often
(74%, vs 70% for token and sliding) with the fewest tokens (about 395 for the
top 3, vs 530 and 546), which is why it's the default. 27 questions is a small
set, so a gap of a question or two isn't conclusive. kb.evaluate indexes
kb/corpus/ afresh each run, so the pages added through /kb don't change these
numbers. To compare sending no docs, the chunks and all the docs with real
Gemini calls, see KNOWLEDGE BASE BENCHMARK below.

## SOFT OUTPUT LIMIT (CSC-19)

An optional add-on, off by default, so the compression levels above (none
included) behave exactly as described unless a request asks for it. There is
no hard cap on replies, so nothing is ever cut off. Send "soft_output_limit": 500
(1 to 1,000,000; GET /ask takes it as a query parameter) and, after the compression stages run,
one line is added to the end of the system prompt asking Gemini to aim for
under 500 output tokens and to always finish its answer anyway. It works with
any compression level, e.g. on top of concise guidance with "light" or "full".
The limit is on the answer only; thinking tokens aren't counted.

A reply that goes over is still sent back whole, with "over_limit": true. Every
row in the db records soft_output_limit, over_limit (1/0) and over_limit_by
(how many output tokens over), and the log line for it is a WARNING.
uv run python db.py summary shows how many replies went over and by how much.
The limit is part of the cache identity, so an answer written for one limit is
not reused for another. Cache hits generate nothing new and have no over-limit
flags.

## EXACT-MATCH CACHE (CSC-18)

    cache="off"      Default. Skip lookup and storage.
    cache="use"      Reuse an exact answer or generate and populate on a miss.
    cache="refresh"  Generate a new answer and replace a successful cached entry.

Identity includes original text, context chunks and sources, system text, model, stages,
and effective pipeline version/settings. Whitespace and None/empty differences
are significant. Only completed, nonblank replies are cached. Failed, partial,
and blank replies are not stored. A failed refresh leaves an older successful
entry usable until its original expiry.

Defaults: CACHE_ENABLED=true, CACHE_MAX_ENTRIES=256, CACHE_TTL_SECONDS=300.
CACHE_ENABLED=false disables storage and lookup regardless of request settings.
Each answer is limited to 1 MiB; LRU eviction bounds entry count. TTL uses a
monotonic clock and is not extended by reads. Expired entries are removed lazily.
Each worker has its own cache; restart clears it. Concurrent misses may each call
Gemini. This cache is for the current stateless API; future tenant context,
conversation history, model options, or tools must be part of cache identity.

A hit skips compression, token counting, and generation. It still gets a new
request ID and telemetry row. Raw/compressed prompt counts are reused, while
newly consumed provider tokens and upstream cost are zero. cache_status is one
of off, disabled, miss, hit, refresh. Gemini's cached_tokens describes provider
prompt caching and is separate from this response cache.

## SEMANTIC CACHE

With cache="use", an exact miss then looks for an earlier question that means
the same (bge-small embeddings, stored in Redis) and returns its answer without
calling Gemini. The same model, system prompt, chunks, stages and soft output
limit are needed for a hit; only the question is compared by meaning.
Code in ``` blocks isn't compared by meaning but has to be the same exactly, so
the same question about an edited file is a miss. The model also puts some
questions that need another answer as close as rewordings, so the cache checks
these itself. Text of more than one line outside the blocks has to be the same
exactly, as the cache can't tell pasted lines (code, a document, an error) from
the question, and so does text with a number, in `inline code` too (a digit or
any other character Unicode counts as a number, like ½, ², ① and Chinese
numerals such as 一 and 十, or a word from zero to twenty, the tens, hundred,
thousand, million, billion): "Should the limit be at least 10?" and "... at
most 10?" are 0.017 apart. Such a prompt only hits when it's asked again in the
same words, and so do many Chinese questions, as many words have 一 (one) in
them, like 一个 (a) and 一下 (a bit). Text of one line
without a number needs the same operators in the same order (+ - * / % ^ = < >
! & | ~, brackets, × ÷ ± · ¬ and the other math symbols, a colon followed by
something other than a space, quote marks other than an apostrophe in a word
(a curly one counts as the straight one), and plus, minus, times, multiplied,
divided, modulo, squared, cubed: "(x + y) * z" and "x + y * z" are 0.028 apart,
"d[key]" and "d(key)" 0.012, "print('x')" and "print(x)" 0.009) and as
many negations (not, no, never, none, nothing, nobody, nowhere, neither, nor,
without, cannot, non, n't: "How do I check if a list is empty?" and "... is not
empty?" are 0.020 apart). A hit is also turned away when the stored question
may ask the opposite: when two words trade places around another ("Is Python
faster than Java?" and "Is Java faster than Python?" are 0.005 apart), a word
only one question has is a word only the other has with un, in, im, il, ir,
non or dis in front ("Is FastAPI thread safe?" and "... thread unsafe?",
0.030), or one has more of the word and and fewer of or than the other ("In
SQL, how do I select users who are admins and active?" and "... admins or
active?", 0.002), but ands or ors added or dropped on their own still hit.
Words like is, do, what, it, a and I may trade places, as rewordings
move them, and so may a phrase moved to the front: "In Python, how do I reverse
a list?" still finds "How do I reverse a list in Python?". Two words of one
letter may not, as those are names ("Is a greater than b?" and "Is b greater
than a?", 0.015). These checks turn away some rewordings too: one that keeps a
number ("What's 17 + 25?" for "What is 17 + 25?", or a name like `utf8`), drops
a bracket, a quote or an operator word ("zip()" and "zip", "the 'yield'
keyword" and "the yield keyword"), says a negation another way ("can't find"
and "fails to find"), names two things in the other order ("Should I use Flask
or FastAPI?" and "... FastAPI or Flask?") or with and for or ("Should I use
tabs or spaces in Python?" and "Tabs and spaces in Python: which should I
use?"), trades I and a around another word ("Do I really need a database?" and
"Is a database really something I need?"), or has into for to.
A question over 64 tokens (about 45 words) without its code blocks skips the
semantic cache: pasted text that long outweighs the question, so another
question about the same text would look the same. A paste on the question's
own line counts as question, so two questions about the same one-line paste (a
sentence, a query, a line of code), or one question about two versions of it,
can still match. `inline code` has to be the same exactly, but it still counts
as part of the question, so two questions about the same inline paste without
a number can match too: a paste goes in a ``` block. The model doesn't see
letter case, accents or spacing either, so a question that differs from a
stored one only in those (indentation in code, True vs true) is a miss. So is
one with a word that looks like code in another letter case, even with other
changes ("What does tar -C do?" and "What does tar -c do", with no question
mark, are 0.004 apart). A word looks like code when it starts with an ASCII
symbol other than (, [ or { and then a letter (-C, +x, \d, %m, $HOME,
@Override) or has a character other than a letter, a digit or an apostrophe
inside it (--help, print(True), os.Path, my_var, String[]), not counting the
punctuation and quote marks at its ends or an 's. A rewording that writes such
a word in another case misses too ("Node.js" and "node.js"), a word with a
hyphen in prose included ("built-in" and "Built-in" at the start of a
sentence), but plain words are compared without their case, as rewordings
change it (How and how). Words with a symbol only at their end are too, so C#
and c# match, but so do a* and A* in a regex ("In a regex, what does a* match?"
and "What does A* match in a regex?", 0.004).
cache="refresh" skips the lookup and stores the new answer, cache="off" skips
both. Hits have cache_status hit and cache_hit "semantic" (exact hits: "exact").
The answer is stored after the reply is sent, so until that's done (usually
milliseconds, longer on a slow Redis) a question that means the same misses the
semantic cache, or gets the stored answer a cache="refresh" is replacing,
unless the exact cache, filled before the reply, has it.

### Settings in .env:

    CACHE_ENABLED=false                     turns off both caches
    EXACT_CACHE_ENABLED=false               turns off only the exact cache
    SEMANTIC_CACHE_ENABLED=false            turns off only the semantic cache
    SEMANTIC_CACHE_TTL_SECONDS=18000        how long entries last from when they're stored
                                            (default 5 hours, not extended by hits)
    SEMANTIC_CACHE_DISTANCE_THRESHOLD=0.04  how close in meaning for a hit: 0 is the
                                            same meaning only, higher is looser

A TTL that isn't a whole number of seconds (1 or more), or a threshold outside
0 to 2, stops the server at startup with a message naming the setting.

Redis has to be running, see REDIS (DOCKER) below. To see what's in the cache:

    uv run python -m cache.semantic list                       (every entry, newest first)
    uv run python -m cache.semantic check "your question"      (closest entries and how close they are)
    uv run python -m cache.semantic clear                      (delete everything, asks first)

To check the distance threshold, cache.evaluate embeds 20 reworded questions
(should hit) and 39 look-alike questions that need a different answer (should
not hit, e.g. optional vs required, and pairs the checks above catch) and
reports the hit and false hit rates. A pair the checks turn away never hits, as
in the cache. It needs the embedding model but not Redis or Gemini:

    uv run python -m cache.evaluate            (at the configured threshold)
    uv run python -m cache.evaluate --sweep    (a range of thresholds)

The default, 0.04, finds 6 of the 20 rewordings and answers 4 of the 39
look-alikes wrongly, and no threshold in the sweep does better on both: 0.02
finds 1 and still answers 3 wrongly, 0.06 finds 7 but answers 6 wrongly, 0.1
finds 12 but answers 11 wrongly. The 4 are words swapped for their opposite
with no shared root (true and false, faster and slower, safe and dangerous, the
same and different), which no check catches. The checks miss other kinds too,
which cache.evaluate doesn't have: a plain word in another letter case after
another change (String and string, or "Is True a keyword in Python?" and "In
Python, is true a keyword?", 0.004), a modal or a form of be, do or have
swapped for another, as rewordings do too (must and can, can and should, was
and is, or did and does: "Must a Python class have an __init__ method?" and
"Can ...?", 0.028, "Who was the CEO of Twitter?" and "Who is the CEO of
Twitter?", 0.014), opposites that share a root but aren't a
word and that word with a negative prefix (inbound and outbound, 0.028), a
negation without its apostrophe or not in the list (isnt, cant, hardly: 0.017
to 0.032), an amount that isn't a number, changed or with other words around
it ("once" and "twice", 0.027, "at least a dozen" and "at most a dozen",
0.004), names swapped when one is also an article or the pronoun I (a in
"Is a a subset of b?" and "Is b a subset of a?", 0.011, i in "Can I check if
i is greater than j?" and "... if j is greater than i?", 0.025), a or i swapped
with a longer name ("Is a bigger than max?" and "Is max bigger than a?",
0.016), and punctuation the checks skip ("{a: b}" and "{a, b}", 0.028). All of
these are as close as a rewording ("Is FastAPI faster than Flask?" and "...
slower than Flask?" are 0.013 apart), and no threshold separates them. That's
why a request opts in to the semantic cache with cache="use".

Redis keeps everything in memory only, nothing is written to disk. Restarting
the server keeps the cache (Redis runs separately); restarting the Redis
container or the computer empties it, and a running server goes on with the
empty cache.

## REDIS (DOCKER)

The semantic cache stores its entries in Redis Stack (Redis plus vector
search), run in Docker. docker-compose.yml in the project folder sets it up:
port 6379 on this computer only (127.0.0.1, since Redis has no password),
at most 3 GB of entries (least recently used are dropped first),
a 4 GB limit for the container, memory only (nothing written to disk), and it
restarts with Docker unless you stop it.

One-time setup:

    1. Install Docker Desktop (https://www.docker.com/products/docker-desktop/)
       and open it. It has to be running for any docker command to work.
    2. From the project folder:
           docker compose up -d
       The first time this downloads the redis/redis-stack-server image.
    3. Check it's up:
           docker ps                                   (redis-cache should be listed)
           docker exec redis-cache redis-cli ping      (should print PONG)

The embedding model (BAAI/bge-small-en-v1.5, about 130 MB) downloads from
Hugging Face the first time the server starts. After that you can add
HF_HUB_OFFLINE=1 to .env so it never checks online again.

Day to day, from the project folder:

    docker compose up -d                      start Redis (if Docker restarted, it usually already is)
    docker compose stop                       stop it, the cache is emptied
    docker compose up -d --force-recreate     apply changes to docker-compose.yml
    docker compose logs -f redis              watch Redis's log
    docker exec -it redis-cache redis-cli     a Redis prompt, e.g. DBSIZE, KEYS semantic_cache:*

The server doesn't start Docker or Redis itself, start them before it. Redis
Insight (a desktop app) can also browse the data: connect to 127.0.0.1:6379.
REDIS_URL in .env points the server at a different Redis.

## TELEMETRY AND PRIVACY

    uv run --frozen python db.py summary
    uv run --frozen python db.py summary --json

The same summary is at GET /telemetry/summary. Both support model, status, since
(inclusive), and until (exclusive) filters, and read the times the same way, as
ISO 8601 (e.g. 2026-10-08 or 2026-10-08T14:30). Naive dates are interpreted as UTC.
A row's model is the GEMINI_MODEL the request was sent to, also for cache hits
and failures, not the version Gemini's reply names. Earlier versions saved the
reply's name in rows Gemini answered (e.g. gemini-3.6-flash for gemini-3.5-flash
requests). Those rows are not rewritten, as a row doesn't say which model it was
sent to, so filtering on GEMINI_MODEL leaves them out: on an older database,
read the summary without a model filter.
Startup and the summary CLI migrate existing databases without deleting rows.
Cache summaries count each status and calculate hit rate over hits plus misses;
off, disabled, and explicit refresh requests do not count as lookups.

New /ask rows and application logs do not store raw prompts or answers. Telemetry
stores a request digest, counts, timings, status, HTTP code, and error type.
Free-form error messages are omitted because providers can echo request/response
content in them. Old log/database content is not rewritten. The proxy keeps answers
only in the opt-in caches, in memory (and Redis's memory for the semantic one).
The benchmarks are different: benchmark saves replies only with --save-replies, but
kb.benchmark always saves each question and answer in kb/results/*/results.jsonl,
and comparison_benchmark always saves the answers in its report.json and prints
them, so delete those results when the questions or documents are private.

## BENCHMARK WORKLOAD AND CACHE EVALUATION (CSC-22)

    uv run --frozen python -m benchmark list
    uv run --frozen python -m benchmark run --repeats 1 --no-judge
    uv run --frozen python -m benchmark run --pipelines none light code full --cache-modes off cold warm --repeats 2 --no-judge
    uv run --frozen python -m benchmark run --stages none code code+concise --repeats 1 --no-judge
    uv run --frozen python -m benchmark run --limits none 512 1024 --repeats 1 --no-judge

--stages and --pipelines select combinations; both accept stage labels and presets.
A label names each stage once: code+code is refused, as it is by POST /ask.

The deterministic workload has 22 cases covering JSON/HTML, Python bugs,
long (150-230 line) Python and JavaScript files, JavaScript behavior,
literal/comment preservation, strict output formats, concise answers, exact
duplicates, changed prompts, and changed system rules.
Default: 22 cases x 3 repeats = 66 proxy requests before retries. The full
comparison above makes 528 proxy requests before retries. Running the benchmark
uses the real configured Gemini API and can incur usage. Tests use mocked calls.

Cache phases are reported separately: off bypasses the cache; cold refreshes
every request; warm starts empty and reuses repetitions. The first miss is part
of warm-phase totals. Reports show quality checks, errors, cache hits, unexpected
hits, changed cached replies, prompt counts, consumed tokens, and latency.
All-attempt totals include retries; missing usage is reported as unknown.
No dollar savings are inferred from the placeholder pricing formulas.

Runs write benchmark/results/<UTC timestamp>/ with telemetry.db, results.jsonl,
graded.jsonl, meta.json, report.md and report.json. Raw answers and potentially
sensitive check diagnostics are omitted by default; grading happens in memory.
Add --save-replies only when retaining answers for later regrading is intended.

    uv run --frozen python -m benchmark report benchmark/results/<run>
    uv run --frozen python -m benchmark grade benchmark/results/<run> --no-judge

report works without retained answers; grade requires --save-replies on the
original run. Without --no-judge, failed eligible checks may send the question,
expected answer, and reply to Jev via OpenRouter when OPEN_ROUTER_KEY is set.
The run metadata records settings and pipeline fingerprints for reproducibility.

## KNOWLEDGE BASE BENCHMARK

    uv run --frozen python -m kb.benchmark
    uv run --frozen python -m kb.benchmark --docs zorbit
    uv run --frozen python -m kb.benchmark --modes none chunks
    uv run --frozen python -m kb.benchmark --limit 3

Compares three ways of giving Gemini the docs for a question, each sent through
the same code as POST /ask with caching and compression off.

    none    just the question, like /ask without kb
    chunks  the top 3 semantic chunks, like /ask with kb=true
    whole   every page of the doc set

There are two doc sets, picked with --docs. fastapi (the default) is the
FastAPI tutorial in kb/corpus/ with the 27 kb.evaluate questions. Gemini
already knows FastAPI, so it shows what the KB adds to a topic the model has
seen. zorbit is the docs of Zorbit, a made-up product, in kb/zorbit/corpus/
with 25 questions in kb/zorbit/cases.py. Gemini can't have seen them, so it can
only answer from what it's given. Each doc set gets its
own index in kb/results/index/, so the KB that /ask uses isn't touched.

The report compares the tokens Gemini reports and how many answers contain an
expected keyword, over the questions answered in every mode. The keyword check
is rough, so check failed answers by hand in results.jsonl before trusting a count.
Each run makes one real Gemini call per question per mode (81 for fastapi, 75
for zorbit) and can incur usage. Whole-docs requests are large, so a free-tier
key may be rate limited, and the run waits and retries (--delay, --retries,
--backoff). Runs write kb/results/<UTC time>-<docs>/ with telemetry.db,
results.jsonl (every answer), summary.json and report.txt.

## VALIDATION

    uv run --frozen pytest -q

All tests use temporary telemetry/log paths and fake provider calls. They cover
legacy behavior, parsing, schema migration, compression semantics, cache identity,
TTL/LRU/limits, zero-usage hits, privacy, CLI payloads, and benchmark phases.
Mocked tests establish implementation behavior. Real model quality, output-token
savings, and live latency still need a benchmark run with valid credentials.


## UI 

    uv run streamlit run ui.py

Requires streamlit. Includes options to enable and disable functions for privacy and speed. 
It opens at http://127.0.0.1:8501 and, like the API, accepts connections from this
computer only (server.address in .streamlit/config.toml).
Images in answers, cached answers and KB search hits are shown as text, not loaded,
Mermaid diagrams as their code, not drawn, and :help[...] as text, not as a help icon whose
tooltip would show images, so text from the model or a KB page can't make your browser
send data to another site. Page names, request ids, cache keys and errors from the API are
escaped too, so they can't show an image or a link either; Streamlit still turns -- and ->
in them into dashes and arrows, and shortcodes like :smile: into emoji.
