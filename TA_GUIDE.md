# TA Guide

## 1. Install

1. **uv** (required).
   - macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. **Docker Desktop** (optional, needed for the semantic cache): https://www.docker.com/products/docker-desktop/. Open it before step 2.
3. **A Gemini API key**: use the key we posted in the Discord channel, or get your own for free at https://aistudio.google.com/apikey. The first time you run `start.py`, it asks you to paste the key into the terminal. Nothing shows while you paste, like a password prompt; press Enter. The key is saved to `project/.env`, so it only asks once.

## 2. Run

```bash
cd project
uv run python start.py
```

It sets everything up and opens the UI at http://127.0.0.1:8501. The API docs
are at http://127.0.0.1:8000/docs. The first run takes a few minutes while it
downloads packages. Press Ctrl+C to stop.

## 3. Try the features (in the UI)

- **Compression:** paste a prompt with a Python code block, choose the `full` pipeline, and compare the original and compressed prompts before sending.
- **Telemetry:** in the Telemetry tab, press **Load summary** to see tokens, cache hits and latency for each request.
- **Exact cache:** set Response cache to **Use** and send the same prompt twice. The second answer comes from the cache.
- **Semantic cache:** with **Use**, ask `How do I reverse a list in Python?`, then `In Python, how do I reverse a list?`. The second is answered from the cache. This needs Docker. The cache is strict on purpose: questions with numbers, code or operators only hit when asked in the same words.
- **Knowledge base:** check **Use knowledge base** and ask `How do I make a query parameter optional?`. You can add your own pages in the Knowledge Hub tab.
- **Soft output limit:** at http://127.0.0.1:8000/docs, send POST /ask with `{"prompt": "Explain HTTP caching", "soft_output_limit": 100}`.

Tests: `cd project && uv run pytest -q`

## 4. Call the API with curl

Leave `start.py` running and open a second terminal. Send a POST to `/ask` with a JSON body:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of Australia?"}'
```

The response is JSON:

```json
{"text": "Canberra...", "request_id": "...", "cache_status": "off", "cache_hit": null, "kb_strategy": null, "over_limit": false}
```

Optional fields, which can be combined in one request:

| Field | Values | What it does |
|---|---|---|
| `compression` | `none`, `light`, `code`, `full` | `light` asks for concise answers, `code` compacts Python/JS code blocks, `full` does both |
| `cache` | `off` (default), `use`, `refresh` | `use` returns a stored answer for the same or a similar prompt |
| `kb` | `true` / `false` | Adds the closest knowledge-base chunks before the prompt |
| `soft_output_limit` | a number, e.g. `100` | Asks the model to keep the answer under that many output tokens |
| `system` | any text | A system instruction for the model |

Examples:

```bash
# send this twice: the second response has "cache_status": "hit", "cache_hit": "exact"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of Australia?", "cache": "use"}'

# semantic cache (needs Docker): send the first, then the reworded second,
# which has "cache_hit": "semantic"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"prompt": "How do I reverse a list in Python?", "cache": "use"}'
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"prompt": "In Python, how do I reverse a list?", "cache": "use"}'

# knowledge base
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"prompt": "How do I make a query parameter optional?", "kb": true}'

# compression and a soft output limit
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"prompt": "Explain how HTTP caching works.", "compression": "full", "soft_output_limit": 100}'

# telemetry totals
curl http://127.0.0.1:8000/telemetry/summary
```

On Windows PowerShell, use `Invoke-RestMethod`, because PowerShell's `curl` isn't the real curl:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" `
  -Body '{"prompt": "What is the capital of Australia?", "cache": "use"}'
```

## If something goes wrong

- **"Docker is not running":** open Docker Desktop, wait for it to start, then run `start.py` again.
- **"Port already in use":** an earlier run is still going. Close it first.
- **Gemini errors:** check `GEMINI_API_KEY` in `project/.env`.
- **Logs:** `project/logs/`.
