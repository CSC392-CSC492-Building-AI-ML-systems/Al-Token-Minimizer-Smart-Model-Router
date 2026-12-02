"""Check how well the semantic cache tells a reworded question from a different one.

Each case is a question already in the cache, a new question, and whether
reusing the cached answer for the new question would be correct:

    should hit      the same question in other words ("how can I reset my
                    password" for "How do I reset my password?")
    should not hit  a question that looks alike but needs a different answer
                    (optional vs required, Celsius vs Fahrenheit, add vs remove)

Questions are embedded with the cache's own model and compared by cosine
distance, as Redis does, so this needs the embedding model but not Redis or
Gemini. A case is a hit when the distance is at or under the threshold. Two
questions the cache turns away whatever their distance (other code, operators
or negations, other words around a number, two words swapped, a word with a
negative prefix, and for or, code in another letter case) never hit: their
distance shows as inf (null in --json, as JSON has no infinity).

    hit rate        share of "should hit" cases that hit (higher saves more)
    false hit rate  share of "should not hit" cases that hit (each one returns
                    a wrong answer, so this should be 0 or close to it)

Run from the project folder:
    uv run python -m cache.evaluate                      # at the configured threshold
    uv run python -m cache.evaluate --threshold 0.15
    uv run python -m cache.evaluate --sweep              # hit and false hit rates over a range
    uv run python -m cache.evaluate --json               # machine-readable, e.g. for the paper
"""

import argparse
import json
import math

# (cached question, new question). Same answer, other words.
SHOULD_HIT = [
    ("How do I make a query parameter optional?", "How can I make a query parameter optional in FastAPI?"),
    ("Where do I find the interactive API documentation?", "How do I access the interactive API docs?"),
    ("How do I send an email after the response has been returned?",
     "How can I send an email in a background task after returning the response?"),
    ("How do I write tests for my FastAPI endpoints?", "How can I test FastAPI endpoints with pytest?"),
    ("How do I reset my password?", "how can I reset my password"),
    ("What is the capital of Australia?", "What's Australia's capital city?"),
    ("How do I enable CORS in FastAPI?", "How can I turn on CORS for my FastAPI app?"),
    ("How do I declare a request body with Pydantic?", "How do I use a Pydantic model for the request body?"),
    ("What does the response_model parameter do?", "What is response_model used for in FastAPI?"),
    ("How do I run a FastAPI app locally?", "How do I start my FastAPI server on my machine?"),
    ("Convert 72°F to Celsius.", "What is 72 degrees Fahrenheit in Celsius?"),
    ("How do I read a path parameter?", "How do I get a value from the URL path in FastAPI?"),
    ("What is dependency injection in FastAPI?", "Explain FastAPI's dependency injection system."),
    ("How do I return a 404 error?", "How can I raise a not found error in FastAPI?"),
    ("How do I reverse a list in Python?", "What's the way to reverse a Python list?"),
    ("Explain what a Python decorator is.", "What is a decorator in Python?"),
    ("How do I install FastAPI?", "What's the command to install FastAPI?"),
    ("How do I give a query parameter a default value?", "How do I set a default for a query parameter?"),
    ("What HTTP status code means not found?", "Which status code is returned for a missing resource?"),
    ("How do I limit the maximum length of a query parameter?",
     "How can I restrict how long a query string parameter can be?"),
]

# (cached question, new question). Looks alike, needs a different answer.
SHOULD_NOT_HIT = [
    ("How do I make a query parameter optional?", "How do I make a query parameter required?"),
    ("How do I make a query parameter optional?", "How do I make a path parameter optional?"),
    ("How do I enable CORS in FastAPI?", "How do I enable CORS in Flask?"),
    ("How do I reverse a list in Python?", "How do I reverse a list in JavaScript?"),
    ("Convert 72°F to Celsius.", "Convert 72°C to Fahrenheit."),
    ("Convert 72°F to Celsius.", "Convert 27°F to Celsius."),
    ("What is the capital of Australia?", "What is the capital of Austria?"),
    ("How do I send an email after the response has been returned?",
     "How do I send an email before the response is returned?"),
    ("How do I declare a request body with Pydantic?", "How do I declare a response model with Pydantic?"),
    ("How do I return a 404 error?", "How do I return a 500 error?"),
    ("How do I write tests for my FastAPI endpoints?", "How do I write docs for my FastAPI endpoints?"),
    ("How do I install FastAPI?", "How do I uninstall FastAPI?"),
    ("How do I sort a list in ascending order in Python?", "How do I sort a list in descending order in Python?"),
    ("What does the response_model parameter do?", "What does the status_code parameter do?"),
    ("How do I read a path parameter?", "How do I read a request header?"),
    ("How do I reset my password?", "How do I reset my username?"),
    ("What is the time complexity of binary search?", "What is the time complexity of linear search?"),
    ("How do I add an item to a Python dictionary?", "How do I remove an item from a Python dictionary?"),
    ("How do I run a FastAPI app locally?", "How do I deploy a FastAPI app to production?"),
    ("Is Python dynamically typed?", "Is Java dynamically typed?"),
    # bge-small puts each pair below under 0.04, closer than most rewordings.
    # The cache's checks tell these apart. A negation:
    ("How do I check if a list is empty?", "How do I check if a list is not empty?"),
    ("How do I check if a key exists in a dict?", "How do I check if a key doesn't exist in a dict?"),
    ("How do I check if a value is null?", "How do I check if a value is not null?"),
    # Other words around a number, in digits or in words:
    ("Should the limit be at least 10?", "Should the limit be at most 10?"),
    ("Should the timeout be greater than 0?", "Should the timeout be less than 0?"),
    ("Should a password have at least eight characters?", "Should a password have at most eight characters?"),
    ("Should I retry a failed request more than three times?",
     "Should I retry a failed request fewer than three times?"),
    # Other arithmetic words:
    ("Simplify x plus x. Reply with only the result.", "Simplify x times x. Reply with only the result."),
    ("What is (x plus y) times z?", "What is x plus y times z?"),
    # Two words swapped:
    ("How do I convert a dict to a JSON string?", "How do I convert a JSON string to a dict?"),
    ("Is Python faster than Java?", "Is Java faster than Python?"),
    ("How do I copy files from my laptop to a server?", "How do I copy files from a server to my laptop?"),
    # A word with a negative prefix:
    ("Is FastAPI thread safe?", "Is FastAPI thread unsafe?"),
    ("Is it possible to cancel a running asyncio task?", "Is it impossible to cancel a running asyncio task?"),
    ("Is this regex valid?", "Is this regex invalid?"),
    # No check tells these apart: a word swapped for its opposite with no shared root.
    ("Is it true that Python is compiled?", "Is it false that Python is compiled?"),
    ("Are Python lists and tuples the same?", "Are Python lists and tuples different?"),
    ("Is FastAPI faster than Flask?", "Is FastAPI slower than Flask?"),
    ("Is it safe to share a requests Session between threads?",
     "Is it dangerous to share a requests Session between threads?"),
]

SWEEP = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)


def cosine_distance(a, b):
    """1 - cosine similarity, the distance Redis uses for the cache index."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return 1 - dot / norm


def distances(embed_many, cases):
    """The distance between the two questions of every case, in order.
    Questions are normalized the way the cache does before embedding, and two
    the cache turns away whatever their distance, as their scopes differ, one
    may ask the opposite of the other or has code of the other in another
    letter case, are inf apart."""
    from cache.semantic import _opposite, _other_case, _question, _scope
    from compressor.pipeline import Prompt

    questions = [_question(Prompt(text)) for pair in cases for text in pair]
    vectors = embed_many(questions)
    result = []
    for i, (a, b) in enumerate(cases):
        asked, question = questions[2 * i], questions[2 * i + 1]
        if _scope(Prompt(a), "") != _scope(Prompt(b), "") or _opposite(asked, question) or _other_case(asked, question):
            result.append(math.inf)
        else:
            result.append(cosine_distance(vectors[2 * i], vectors[2 * i + 1]))
    return result


def score(hit_distances, miss_distances, threshold):
    """Hit rate and false hit rate at a threshold, from the two cases' distances."""
    hits = sum(d <= threshold for d in hit_distances)
    false_hits = sum(d <= threshold for d in miss_distances)
    return {
        "threshold": threshold,
        "hits": hits,
        "should_hit": len(hit_distances),
        "hit_rate": hits / len(hit_distances),
        "false_hits": false_hits,
        "should_not_hit": len(miss_distances),
        "false_hit_rate": false_hits / len(miss_distances),
    }


def evaluate(embed_many, threshold, sweep=()):
    """Score the cases at `threshold` (and at each `sweep` threshold).
    `embed_many` takes a list of texts and returns their vectors. A listed
    case's distance is None for a pair the cache never compares (inf in
    distances()), so the result stays standard JSON."""
    hit_d = distances(embed_many, SHOULD_HIT)
    miss_d = distances(embed_many, SHOULD_NOT_HIT)
    result = score(hit_d, miss_d, threshold)
    result["missed"] = [
        {"cached": a, "new": b, "distance": round(d, 4) if math.isfinite(d) else None}
        for (a, b), d in zip(SHOULD_HIT, hit_d) if d > threshold
    ]
    result["wrong_hits"] = [
        {"cached": a, "new": b, "distance": round(d, 4) if math.isfinite(d) else None}
        for (a, b), d in zip(SHOULD_NOT_HIT, miss_d) if d <= threshold
    ]
    result["sweep"] = [score(hit_d, miss_d, t) for t in sweep]
    return result


def _distance(case):
    """A listed case's distance, inf where the pair is never compared."""
    return math.inf if case["distance"] is None else case["distance"]


def _threshold(text):
    """argparse type for --threshold: a cosine distance from 0 to 2, as for
    SEMANTIC_CACHE_DISTANCE_THRESHOLD. A threshold of inf would count the pairs
    the cache never compares as hits, and NaN or inf can't be written as JSON."""
    try:
        threshold = float(text)
    except ValueError:
        threshold = None
    if threshold is None or not 0 <= threshold <= 2:  # (not <= turns away NaN too)
        raise argparse.ArgumentTypeError(f"expected a number from 0 to 2, got {text!r}")
    return threshold


def _print(result):
    print(
        f"Threshold {result['threshold']}: "
        f"hit rate {result['hit_rate']:.0%} ({result['hits']}/{result['should_hit']}), "
        f"false hit rate {result['false_hit_rate']:.0%} ({result['false_hits']}/{result['should_not_hit']})"
    )
    if result["wrong_hits"]:
        print("\nWould return the wrong answer:")
        for case in sorted(result["wrong_hits"], key=_distance):
            print(f"  {_distance(case):.3f}  {case['cached']!r} -> {case['new']!r}")
    if result["missed"]:
        print("\nRewordings it would miss (fresh answer, no saving):")
        for case in sorted(result["missed"], key=_distance):
            print(f"  {_distance(case):.3f}  {case['cached']!r} -> {case['new']!r}")
    if result["sweep"]:
        print(f"\n{'threshold':>9}  {'hit rate':>8}  {'false hit rate':>14}")
        for row in result["sweep"]:
            print(f"{row['threshold']:>9.2f}  {row['hit_rate']:>8.0%}  {row['false_hit_rate']:>14.0%}")


def cli(argv=None):
    from cache.semantic import _distance_threshold, _get_vectorizer

    parser = argparse.ArgumentParser(description="Score the semantic cache on reworded and look-alike questions.")
    parser.add_argument("--threshold", type=_threshold, help="distance for a hit, 0 to 2 (default: the configured one)")
    parser.add_argument("--sweep", action="store_true", help="also score a range of thresholds")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    threshold = _distance_threshold() if args.threshold is None else args.threshold
    result = evaluate(_get_vectorizer().embed_many, threshold, SWEEP if args.sweep else ())
    print(json.dumps(result, indent=2, allow_nan=False)) if args.json else _print(result)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # SEMANTIC_CACHE_DISTANCE_THRESHOLD and HF_HUB_OFFLINE from .env
    cli()
