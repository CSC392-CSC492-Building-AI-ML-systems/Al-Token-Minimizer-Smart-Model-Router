# Retries and Errors

Work fails. Networks drop, APIs time out and bugs ship. This page explains what Zorbit does when a handler fails and how to read Zorbit's error codes.

## What counts as a failure

An attempt fails when:

* the handler raises an exception, or
* the handler runs longer than the visibility timeout without its keeper sending heartbeats.

A keeper that is marked lost (see Configuration) doesn't cause a failed attempt. Its pulses are just handed to another keeper.

## How many attempts

By default a pulse gets **11 attempts** in total: the first try plus up to 10 retries. Change it per lane in `zorbit.toml`:

```toml
[retry]
max_attempts = 5
```

or for a single pulse when you emit it:

```python
client.emit("emails", payload, max_attempts=3)
```

The per-pulse value wins over the lane's.

## Waiting between attempts

Zorbit waits longer after each failure, using what it calls the **staircase**. The waits after the first few failures are 3 seconds, 8 seconds, 21 seconds, 55 seconds, then 144 seconds, and every wait after that is also 144 seconds.

Each wait gets up to 10% random jitter added, so pulses that failed together don't all retry at the same moment.

A handler can ask for a specific wait instead, by raising `zorbit.Retry`:

```python
@keeper.handles("billing-sync")
def sync(pulse):
    response = billing_api.push(pulse.payload)
    if response.status == 429:
        raise zorbit.Retry(after="2m")  # their rate limit resets in two minutes
```

`zorbit.Retry` still uses up an attempt.

## Failing on purpose without retrying

Sometimes retrying can't help, for example when the payload refers to a user that has been deleted. Raise `zorbit.Skip` and the keeper acks the pulse as if it succeeded, records the reason in the Ledger, and never retries it:

```python
@keeper.handles("emails")
def send(pulse):
    user = users.get(pulse.payload["user_id"])
    if user is None:
        raise zorbit.Skip("user was deleted")
    mailer.send(user.email, pulse.payload["template"])
```

Skipped pulses don't go to the Crypt.

## The Crypt

When a pulse has used all of its attempts, it moves to the lane's Crypt. Pulses stay in the Crypt for **9 days** on every plan, then they're deleted for good.

List what's in it:

```console
$ zorb crypt list thumbnails
pl_8fK2mQ  11 attempts  last error: TimeoutError  2 days ago
pl_9xQ1Rt  11 attempts  last error: KeyError 'sizes'  2 days ago
```

Once you've fixed the bug, send them back to the lane:

```console
$ zorb crypt replay thumbnails
Replayed 2 pulses into thumbnails
```

Replayed pulses start again with a full set of attempts. Add `--pulse pl_8fK2mQ` to replay one pulse only.

## Error codes

API errors have a code that starts with `ZB-`. The SDK raises `zorbit.ZorbitError` with the code in `.code`.

Only **ZB-5xx** errors and network timeouts are retried automatically by the SDK when emitting. ZB-4xx errors mean the request itself is wrong, so sending it again won't help, and ZB-7xx errors mean the lane is in a state that needs a person to look at it.

| Code | Meaning |
|---|---|
| ZB-400 | Bad request, such as an invalid lane name |
| ZB-401 | Missing or wrong token |
| ZB-403 | The token is the wrong kind for this action |
| ZB-409 | A pulse with the same once key was already emitted |
| ZB-413 | Payload larger than 256 KB |
| ZB-429 | Over the lane's pulses-per-minute budget |
| ZB-503 | No keepers have claimed from this lane recently |
| ZB-777 | The lane is frozen |

ZB-503 is a warning returned alongside a successful emit: the pulse is stored, but nothing seems to be running to process it.

ZB-777 means someone froze the lane with `zorb lane freeze`. Emitting still works, but keepers can't claim anything until the lane is thawed. See CLI Reference.
