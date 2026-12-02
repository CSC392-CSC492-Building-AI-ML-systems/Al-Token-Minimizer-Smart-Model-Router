"""Single-turn questions used by the RAG comparison benchmark.

Add a case to CASES to run the same baseline, proxy, exact-cache, and
semantic-cache checks for another question and its paraphrase. A paraphrase
passes every check of the semantic cache's lookup() but the distance: it has
its question's scope (cache.semantic needs code, numbers and operators, among
other things, to be the same), and no other check turns it away (two words
trading places around another, say), so its semantic step is about how close
the wording is. That's also why the long-app questions say "an error" rather
than giving its status code.

The long-app cases paste a whole FastAPI app (LONG_APP, about 170 lines) after
the question, the way people ask about their own code, so code compression has
real code to work on. The question goes first: KB retrieval embeds the whole
prompt, and the embedding model reads only its first 512 tokens (LONG_APP alone
is about 1600). The semantic cache leaves code blocks out of what it embeds, so
for it the order doesn't matter.
"""

LONG_APP = '''"""Orders service for the campus store.

Run with: fastapi dev orders_app.py
"""

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Campus store orders")

# In-memory data until the database migration lands.
USERS = {
    1: {"id": 1, "name": "Ava Patel", "email": "ava@example.com", "admin": True},
    2: {"id": 2, "name": "Liam Nguyen", "email": "liam@example.com", "admin": False},
    3: {"id": 3, "name": "Mia Kowalski", "email": "mia@example.com", "admin": False},
}
ITEMS = {
    "NB-01": {"sku": "NB-01", "name": "Dotted notebook", "price": 12.99, "stock": 40, "tags": ["paper"]},
    "PEN-12": {"sku": "PEN-12", "name": "Gel pen 12-pack", "price": 8.99, "stock": 120, "tags": ["pens"]},
    "MUG-07": {"sku": "MUG-07", "name": "Travel mug", "price": 21.99, "stock": 15, "tags": ["kitchen"]},
    "LAMP-2": {"sku": "LAMP-2", "name": "Desk lamp", "price": 39.99, "stock": 0, "tags": ["desk"]},
}
ORDERS = {}
CURRENT_USER_ID = 2  # until auth is wired up, every request is Liam


class OrderLine(BaseModel):
    sku: str
    quantity: int


class OrderIn(BaseModel):
    lines: list[OrderLine]
    note: str | None = None


class OrderOut(BaseModel):
    id: int
    user_id: int
    lines: list[OrderLine]
    total: float
    created_at: datetime
    note: str | None = None


def find_user(user_id):
    user = USERS.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


def price_lines(lines):
    """Total price of some order lines, checking stock as it goes."""
    total = 0.0
    for line in lines:
        item = ITEMS.get(line.sku)
        if item is None:
            raise HTTPException(status_code=404, detail=f"No item {line.sku}")
        if line.quantity <= 0:
            raise HTTPException(status_code=422, detail="Quantity must be positive")
        if item["stock"] < line.quantity:
            raise HTTPException(status_code=409, detail=f"Only {item['stock']} of {line.sku} left")
        total += item["price"] * line.quantity
    return round(total, 2)


@app.get("/")
def root():
    return {"service": "orders", "items": len(ITEMS), "orders": len(ORDERS)}


@app.get("/users/{user_id}")
def read_user(user_id: int):
    """One user's public profile."""
    user = find_user(user_id)
    return {"id": user["id"], "name": user["name"]}


@app.get("/users/me")
def read_current_user():
    """The signed-in user's full profile, including their email."""
    return find_user(CURRENT_USER_ID)


@app.get("/items")
def list_items(q: str, in_stock: bool = False, skip: int = 0, limit: int = 20):
    """Search the catalog by name. q is the search text."""
    results = []
    for item in ITEMS.values():
        if q.lower() not in item["name"].lower():
            continue
        if in_stock and item["stock"] == 0:
            continue
        results.append(item)
    return results[skip : skip + limit]


@app.get("/items/{sku}")
def read_item(sku: str):
    item = ITEMS.get(sku)
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found")
    return item


@app.post("/orders", response_model=OrderOut, status_code=201)
def create_order(order: OrderIn):
    """Place an order for the current user and take the items out of stock."""
    total = price_lines(order.lines)
    for line in order.lines:
        ITEMS[line.sku]["stock"] -= line.quantity
    order_id = len(ORDERS) + 1
    saved = {
        "id": order_id,
        "user_id": CURRENT_USER_ID,
        "lines": order.lines,
        "total": total,
        "created_at": datetime.now(timezone.utc),
        "note": order.note,
    }
    ORDERS[order_id] = saved
    return saved


@app.get("/orders/{order_id}", response_model=OrderOut)
def read_order(order_id: int):
    order = ORDERS.get(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    if order["user_id"] != CURRENT_USER_ID and not USERS[CURRENT_USER_ID]["admin"]:
        raise HTTPException(status_code=403, detail="Not your order")
    return order


@app.delete("/orders/{order_id}", status_code=204)
def cancel_order(order_id: int):
    """Cancel an order and put its items back in stock."""
    order = ORDERS.pop(order_id, None)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    for line in order["lines"]:
        ITEMS[line.sku]["stock"] += line.quantity


@app.get("/reports/stock")
def stock_report(threshold: int = 10):
    """Items that are running low, lowest stock first."""
    low = [item for item in ITEMS.values() if item["stock"] <= threshold]
    low.sort(key=lambda item: item["stock"])
    return {
        "threshold": threshold,
        "count": len(low),
        "items": [{"sku": item["sku"], "stock": item["stock"]} for item in low],
    }
'''


def _with_app(question):
    """A question followed by the pasted app, as one prompt."""
    return f"{question}\n\n```python\n{LONG_APP}```"


CASES = (
    {
        "id": "code-heavy-json-endpoint",
        "question": "Show a Python example of a FastAPI POST endpoint that accepts a JSON request body validated with a Pydantic item model.",
        "paraphrase": "How do I define a POST route that receives JSON data checked by a Pydantic schema?",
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
        "paraphrase": "How do I configure CORS when my React frontend on another port can't call the API?",
        "expected_evidence": "allow_origins",
        # A one-sentence answer names the middleware, not its allow_origins argument
        "expected_answer_evidence": "CORSMiddleware",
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
    {
        "id": "long-app-route-order",
        "question": _with_app(
            "In my FastAPI app below, GET /users/me returns an error saying user_id must be an "
            "integer. Why does that happen and how do I fix it?"
        ),
        "paraphrase": _with_app(
            "Why is my /users/me route being matched by the user_id route in the FastAPI app "
            "below, giving an error, and how do I fix it?"
        ),
        "expected_evidence": "/users/me",
        "expected_answer_evidence": "/users/me",
        "system": "Answer in at most three sentences using the supplied documentation.",
        "compression_stages": ["code"],
    },
    {
        "id": "long-app-optional-query",
        "question": _with_app(
            "In my FastAPI app below, calling GET /items without ?q= returns a 'Field required' "
            "error. How do I make the q query parameter optional?"
        ),
        "paraphrase": _with_app(
            "How can I let clients call GET /items without ?q= in the FastAPI app below, "
            "instead of getting a 'Field required' error?"
        ),
        "expected_evidence": "q: str | None = None",
        "expected_answer_evidence": "None",
        "system": "Answer in at most three sentences using the supplied documentation.",
        "compression_stages": ["code"],
    },
    {
        "id": "long-app-testing",
        "question": _with_app(
            "How do I write a test for the create_order endpoint in my FastAPI app below "
            "without starting the server?"
        ),
        "paraphrase": _with_app(
            "How can I test create_order in the FastAPI app below from pytest, without "
            "running uvicorn?"
        ),
        "expected_evidence": "TestClient",
        "expected_answer_evidence": "TestClient",
        "system": "Answer in at most three sentences using the supplied documentation.",
        "compression_stages": ["code"],
    },
)
