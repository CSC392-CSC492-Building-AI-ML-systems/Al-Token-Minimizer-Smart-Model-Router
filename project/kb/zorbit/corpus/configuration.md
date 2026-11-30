# Configuration

Zorbit reads settings from four places. When the same setting is in more than one, the first one in this list wins:

1. Command-line flags, such as `zorb lane create --max-inflight 20`
2. `zorbit.toml` in the current directory
3. Environment variables starting with `ZORBIT_`
4. Built-in defaults

Note that `zorbit.toml` wins over environment variables. This surprises people who are used to other tools, so if a setting seems to be ignored, check whether `zorbit.toml` sets it too.

## An example zorbit.toml

```toml
region = "fra2"

[lane]
max_inflight = 20
visibility_timeout = "45s"

[keeper]
concurrency = 8
heartbeat_seconds = 17
heartbeat_grace = 3

[retry]
max_attempts = 11
```

The sections below explain each setting.

## Lane settings

### max_inflight

The most pulses from this lane that can be claimed but not yet acked at the same time, **across all keepers**. The default is 12.

When a lane reaches its limit, keepers simply get no new pulses from it until some finish. Raise it when you add keepers; lower it to protect a slow downstream service, like a third-party API with its own rate limit.

Don't confuse this with the keeper's `concurrency` setting below. `max_inflight` limits the whole lane; `concurrency` limits one keeper process.

### visibility_timeout

How long a keeper can hold a claimed pulse before Zorbit assumes something went wrong and makes it available again. The default is `"45s"`. Heartbeats extend it, so a long-running handler is fine as long as its keeper keeps sending heartbeats.

## Keeper settings

### concurrency

How many pulses one keeper process runs at the same time. The default is 4. Each pulse runs in its own thread, so for CPU-heavy work you'll usually want more keeper processes rather than a higher `concurrency`.

### heartbeat_seconds and heartbeat_grace

A keeper sends a heartbeat every `heartbeat_seconds` (default 17). If Zorbit misses `heartbeat_grace` heartbeats in a row (default 3), it marks the keeper as lost and makes all of its claimed pulses available to other keepers.

So with the defaults, a keeper is considered lost after 17 × 3 = 51 seconds without a heartbeat. Those pulses are not counted as failed attempts, because the handler never got a chance to finish.

If your keepers run on machines that pause often, such as laptops or spot instances, raise `heartbeat_grace` rather than `heartbeat_seconds`.

## Environment variables

| Variable | What it sets |
|---|---|
| `ZORBIT_LANE_TOKEN` | Token used by `zorbit.Client` |
| `ZORBIT_KEEPER_TOKEN` | Token used by `zorbit.Keeper` |
| `ZORBIT_REGION` | Region, `yul1` if unset |
| `ZORBIT_LOG_LEVEL` | `debug`, `info` (default), `warning` or `error` |
| `ZORBIT_CONFIG` | Path to a `zorbit.toml` other than the one in the current directory |

Any setting in `zorbit.toml` can also be set as an environment variable by joining the section and name with double underscores, in capitals: `ZORBIT_KEEPER__CONCURRENCY=8`. Remember that `zorbit.toml` still wins if it sets the same thing.

## Changing settings on a running lane

Lane settings can be changed without restarting anything:

```console
$ zorb lane set thumbnails max_inflight=40
thumbnails: max_inflight 12 -> 40
```

Keeper settings are read when the keeper starts, so restart keepers after changing them. Use `zorb drain` so running pulses aren't interrupted (see CLI Reference).
