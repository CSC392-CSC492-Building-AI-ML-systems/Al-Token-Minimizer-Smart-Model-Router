# Python SDK Reference

```bash
pip install zorbit-sdk
```

## zorbit.Client

Used by code that emits work, such as a web app.

```python
client = zorbit.Client(token=None, region=None, timeout=10)
```

* `token`: a lane token. If it's `None`, the client reads `ZORBIT_LANE_TOKEN`.
* `region`: `yul1`, `fra2` or `syd3`. If it's `None`, the client reads `zorbit.toml`, then `ZORBIT_REGION`, then uses `yul1`.
* `timeout`: seconds to wait for Zorbit to answer an emit.

### client.emit

```python
pulse = client.emit(
    lane,
    payload,
    once=None,
    delay=None,
    at=None,
    max_attempts=None,
    priority="normal",
)
```

* `payload` must be JSON-serializable and at most 256 KB.
* `once`: a once key, so emitting the same work twice is safe. See Authentication and Limits.
* `delay` / `at`: run later. See Scheduling.
* `max_attempts`: overrides the lane's retry setting for this pulse.
* `priority`: `"low"`, `"normal"` or `"high"`. High-priority pulses are claimed before normal ones in the same lane, but there is no priority between lanes.

Returns a `Pulse` with `.id`, `.lane`, `.budget` and `.budget_reset`.

### client.emit_many

Emit up to 100 pulses in one request. Each counts towards the budget separately.

```python
client.emit_many("thumbnails", [{"image_id": i} for i in image_ids])
```

## zorbit.Keeper

Used by worker processes.

```python
keeper = zorbit.Keeper(lanes, token=None, concurrency=None)
```

* `lanes`: the lanes to claim from.
* `token`: a keeper token, or `None` to read `ZORBIT_KEEPER_TOKEN`.
* `concurrency`: overrides the `concurrency` setting from Configuration.

### @keeper.handles

Registers the function that runs pulses from a lane:

```python
@keeper.handles("thumbnails")
def make_thumbnails(pulse):
    ...
```

The function gets one argument, a `Pulse` with `.id`, `.payload`, `.attempt` (starting at 1) and `.emitted_at`. Each lane can have one handler.

What happens next depends on how the function ends:

| The handler | Result |
|---|---|
| returns | the pulse is acked |
| raises `zorbit.Skip` | acked, not retried, reason saved in the Ledger |
| raises `zorbit.Retry(after=...)` | failed attempt, retried after that wait |
| raises any other exception | failed attempt, retried on the staircase |

### keeper.run

Starts claiming and blocks until the process is stopped. On SIGTERM the keeper stops claiming, waits for running pulses to finish (up to 30 seconds), then exits. This is the same as `zorb drain` with the default grace period.

### Async handlers

Handlers can be `async def`. The keeper then runs pulses on an event loop instead of threads, and `concurrency` is the number of pulses awaited at once:

```python
@keeper.handles("webhooks")
async def deliver(pulse):
    async with httpx.AsyncClient() as http:
        await http.post(pulse.payload["url"], json=pulse.payload["body"])
```

Don't mix sync and async handlers in one keeper.

## Testing your handlers

`zorbit.testing` runs handlers without a network connection:

```python
from zorbit.testing import FakeLane

def test_thumbnails_are_made():
    lane = FakeLane(keeper)
    lane.emit("thumbnails", {"image_id": 42, "sizes": [64]})
    result = lane.run_all()
    assert result.acked == 1
```

`FakeLane` follows the same retry and skip rules as the real service, but with no waits between attempts.
