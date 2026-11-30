"""Pages the user "uploads" and the questions asked about them.

The KB ships empty, so each scenario's KB holds only its own pages. Each
question has:

    page      the page that answers it (the question runs in every scenario
              that includes this page)
    evidence  text in that page next to the answer; retrieval counts as a hit
              when a retrieved chunk contains it
    answer    the reply passes if it contains any of these (case-insensitive)
"""

QUERY_PARAMS = "tutorial-query-params.md"
PATH_PARAMS = "tutorial-path-params.md"

# name -> the pages uploaded in that scenario
SCENARIOS = {
    "1-page": (QUERY_PARAMS,),
    "2-pages": (QUERY_PARAMS, PATH_PARAMS),
}

QUESTIONS = (
    {
        "id": "optional-query",
        "page": QUERY_PARAMS,
        "question": "How do I make a query parameter optional?",
        "evidence": "q: str | None = None",
        "answer": ("None",),
    },
    {
        "id": "limit-default",
        "page": QUERY_PARAMS,
        "question": "In the skip and limit example, if I call /items/?skip=20, what value does limit get?",
        "evidence": "skip=20",
        "answer": ("10",),
    },
    {
        "id": "bool-values",
        "page": QUERY_PARAMS,
        "question": "If a query parameter is declared as bool, what does ?short=on turn into?",
        "evidence": "short=yes",
        "answer": ("true",),
    },
    {
        "id": "bool-invalid",
        "page": QUERY_PARAMS,
        "question": "What happens if a client sends ?short=maybe for a bool query parameter?",
        "evidence": "short=maybe",
        "answer": ("422",),
    },
    {
        "id": "required-query",
        "page": QUERY_PARAMS,
        "question": "How do I make a query parameter required?",
        "evidence": "needy",
        "answer": ("default",),
    },
    {
        "id": "enum-values",
        "page": PATH_PARAMS,
        "question": "How do I limit a path parameter to a fixed set of allowed values?",
        "evidence": "class ModelName(str, Enum)",
        "answer": ("Enum",),
    },
    {
        "id": "route-order",
        "page": PATH_PARAMS,
        "question": "My /users/me route is caught by /users/{user_id}. How do I fix it?",
        "evidence": "/users/me",
        "answer": ("before", "first"),
    },
    {
        "id": "path-with-slashes",
        "page": PATH_PARAMS,
        "question": "Can a path parameter contain a file path with slashes in it?",
        "evidence": ":path",
        "answer": (":path",),
    },
    {
        "id": "wrong-type",
        "page": PATH_PARAMS,
        "question": "What does the client get if it sends text where my path parameter expects an int?",
        "evidence": "int_parsing",
        "answer": ("422", "int_parsing", "validation"),
    },
    {
        "id": "enum-value",
        "page": PATH_PARAMS,
        "question": "How do I get the actual string value out of an Enum path parameter?",
        "evidence": ".value",
        "answer": (".value",),
    },
)
