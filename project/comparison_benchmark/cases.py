"""Single-turn questions used by the RAG comparison benchmark.

Add a case to CASES to run the same baseline, proxy, exact-cache, and
semantic-cache checks for another question and its paraphrase.
"""

CASES = (
        {
        "id": "code-heavy-json-endpoint",
        "question": "Show a Python example of a FastAPI POST endpoint that accepts a JSON request body validated with a Pydantic item model.",
        "paraphrase": "How do I define a Pydantic schema and use it to receive JSON data in a POST route?",
        "expected_evidence": "class Item(BaseModel)",
        "expected_answer_evidence": "BaseModel",
        "system": "Answer with a concise Python code example using only the supplied context.",
        "compression_stages": ["code"],
    },
    {
        "id": "interactive-api-docs",
        "question": "Where do I find the interactive API documentation?",
        "paraphrase": "How do I access the interactive API docs?",
        "expected_evidence": "/docs",
        "system": "Answer in one short sentence using only the supplied context.",
        "compression_stages": ["code"],
    },
    {
        "id": "optional-query-parameter",
        "question": "How do I make a query parameter optional?",
        "paraphrase": "How can I make a query parameter optional in FastAPI?",
        "expected_evidence": "q: str | None = None",
        "expected_answer_evidence": "None",
        "system": "Answer in one short sentence using only the supplied context.",
        "compression_stages": ["code"],
    },
    {
        "id": "cors-cross-origin",
        "question": "My React app on another port can't call my API, what do I set up?",
        "paraphrase": "How do I configure CORS so my React frontend on another port can call the API?",
        "expected_evidence": "allow_origins",
        "system": "Answer in one short sentence using only the supplied context.",
        "compression_stages": ["code"],
    },
    {
        "id": "background-email-task",
        "question": "How do I send an email after the response has been returned?",
        "paraphrase": "How can I send an email in a background task after returning the response?",
        "expected_evidence": "add_task",
        "system": "Answer in one short sentence using only the supplied context.",
        "compression_stages": ["code"],
    },
    {
        "id": "testing-with-testclient",
        "question": "How do I write tests for my FastAPI endpoints?",
        "paraphrase": "How can I test FastAPI endpoints with pytest?",
        "expected_evidence": "TestClient",
        "system": "Answer in one short sentence using only the supplied context.",
        "compression_stages": ["code"],
    },
)
