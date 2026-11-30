# Quickstart

This guide takes you from nothing to a working lane, a keeper and your first pulse in about ten minutes.

## Install the SDK

Zorbit's Python SDK needs Python 3.9 or newer. The package on PyPI is called `zorbit-sdk`, but you import it as `zorbit`:

```bash
pip install zorbit-sdk
```

The `zorb` command-line tool is an optional extra, because many keepers run in containers that don't need it. To get it too:

```bash
pip install "zorbit-sdk[cli]"
```

Check it worked:

```console
$ zorb whoami
not signed in, run `zorb login`
```

## Sign in and create a lane

```console
$ zorb login
Opened https://app.zorbit.dev/cli-login in your browser...
Signed in as maya@example.com (team: acme)

$ zorb lane create thumbnails
Created lane thumbnails in yul1
```

The lane is created in your default region. Pass `--region fra2` (or `syd3`) to put it somewhere else.

## Get a token

Your code needs a token to talk to Zorbit. For this guide, create one lane token for the web app and one keeper token for the worker:

```console
$ zorb token create --lane thumbnails --kind lane
zl_4hT9wQe2...

$ zorb token create --lane thumbnails --kind keeper
zk_Vb81LmPa...
```

The two kinds of token can do different things; see Authentication and Limits. Put them in environment variables rather than in your code:

```bash
export ZORBIT_LANE_TOKEN=zl_4hT9wQe2...
export ZORBIT_KEEPER_TOKEN=zk_Vb81LmPa...
```

## Emit your first pulse

In your web app:

```python
import zorbit

client = zorbit.Client()  # reads ZORBIT_LANE_TOKEN

pulse = client.emit("thumbnails", {"image_id": 42, "sizes": [64, 256]})
print(pulse.id)  # pl_...
```

`emit` returns as soon as Zorbit has stored the pulse. Nothing has run yet: that's the keeper's job.

## Run a keeper

In a separate file, say `worker.py`:

```python
import zorbit

keeper = zorbit.Keeper(lanes=["thumbnails"])  # reads ZORBIT_KEEPER_TOKEN


@keeper.handles("thumbnails")
def make_thumbnails(pulse):
    image_id = pulse.payload["image_id"]
    for size in pulse.payload["sizes"]:
        resize(image_id, size)


keeper.run()
```

Start it:

```console
$ python worker.py
keeper k_7Qp2 claiming from thumbnails (concurrency 4)
pl_8fK2mQ thumbnails ok in 812 ms
```

When your handler returns normally, the keeper acks the pulse and it's done. If the handler raises an exception, the attempt counts as a failure and the pulse will be retried, as described in Retries and Errors.

## Watch it live

`zorb tail` shows pulses as they move through a lane:

```console
$ zorb tail thumbnails
12:04:31 pl_8fK2mQ emitted
12:04:31 pl_8fK2mQ claimed by k_7Qp2 (attempt 1)
12:04:32 pl_8fK2mQ acked
```

## Next steps

* Tune how much work runs at once in Configuration.
* Decide what should happen when work fails in Retries and Errors.
* Replace your cron jobs with tides in Scheduling.
