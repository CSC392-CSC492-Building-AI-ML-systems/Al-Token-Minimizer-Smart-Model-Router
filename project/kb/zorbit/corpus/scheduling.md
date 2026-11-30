# Scheduling

Zorbit can emit pulses for you on a schedule. A recurring schedule is called a **tide**. Tides belong to a lane and emit an ordinary pulse into it each time they fire, so the same keepers and retry rules apply.

There are two ways to run something later: delayed pulses, for one-off work, and tides, for work that repeats.

## Delayed pulses

To run a single pulse later, pass `delay` or `at` when you emit it:

```python
client.emit("emails", {"template": "trial-ending"}, delay="3d")
client.emit("reports", {"month": "2026-10"}, at="2026-11-01T06:00:00Z")
```

`delay` takes a number with a unit: `s`, `m`, `h` or `d`. The longest delay is 35 days. A delayed pulse counts towards the lane's budget when it is emitted, not when it runs.

## Creating a tide

From the CLI:

```console
$ zorb tide create thumbnails nightly-cleanup --schedule "daily 02:00" --payload '{"task": "cleanup"}'
Created tide nightly-cleanup on thumbnails
```

Or from Python:

```python
client.tides.create(
    lane="thumbnails",
    name="nightly-cleanup",
    schedule="daily 02:00",
    payload={"task": "cleanup"},
)
```

## Schedule syntax

Tides don't use cron syntax. A schedule is one of these forms:

| Schedule | Fires |
|---|---|
| `@every 90s` | every 90 seconds |
| `@every 15m` | every 15 minutes |
| `daily 02:00` | every day at 02:00 |
| `mon,thu 06:30` | Mondays and Thursdays at 06:30 |
| `monthly 1 09:00` | on the 1st of each month at 09:00 |

`@every` intervals must be at least 30 seconds.

## Time zones

Times in a schedule are in the lane's **region time zone** unless you set one. A lane in `yul1` uses America/Toronto, `fra2` uses Europe/Berlin and `syd3` uses Australia/Sydney. Daylight saving time is applied automatically.

To use another time zone, pass `tz`:

```console
$ zorb tide create reports weekly --schedule "mon 08:00" --tz UTC
```

`@every` schedules don't depend on the time zone.

## Jitter

If many tides fire at the same time, for example lots of `daily 00:00` tides, they all emit at once. Add jitter to spread them out:

```python
client.tides.create(lane="reports", name="daily-rollup", schedule="daily 00:00", jitter="10%")
```

For a daily tide, `jitter="10%"` means the pulse is emitted at a random time up to 2.4 hours after midnight. The default jitter is none.

## Frozen lanes and missed tides

While a lane is frozen, its tides still fire on schedule but the pulses wait, because keepers can't claim them.

If a tide is **paused** instead (`zorb tide pause`), it doesn't fire at all, and by default those missed runs are dropped when you resume it. Set `catch_up = true` on the tide to have Zorbit emit the missed runs when it's resumed, up to a maximum of 3.

```console
$ zorb tide set thumbnails nightly-cleanup catch_up=true
```

## Listing and removing tides

```console
$ zorb tide list thumbnails
nightly-cleanup  daily 02:00  America/Toronto  next: 2026-11-28 02:00
$ zorb tide delete thumbnails nightly-cleanup
```
