# CLI Reference

The `zorb` command manages lanes, tokens, tides and keepers from a terminal. It's installed with the `cli` extra of the SDK (see Quickstart).

Every command accepts `--region` and `--json`. Commands that act on a lane take the lane name as their first argument.

## Account

| Command | Does |
|---|---|
| `zorb login` | Sign in through your browser |
| `zorb logout` | Forget the saved sign-in |
| `zorb whoami` | Show the signed-in user and team |

## Lanes

```console
$ zorb lane create thumbnails --max-inflight 20
$ zorb lane list
$ zorb lane set thumbnails max_inflight=40
$ zorb lane delete thumbnails
```

`zorb lane delete` refuses to delete a lane that still has pulses waiting, unless you add `--force`.

### Freezing a lane

To pause all work on a lane, for example during an incident with a service your handlers call, freeze it:

```console
$ zorb lane freeze billing-sync --reason "billing API outage"
billing-sync is frozen. Emits are accepted; nothing will be claimed.
```

While a lane is frozen, emits still succeed, but keepers get ZB-777 when they try to claim, and they wait and try again every 30 seconds. Pulses that were already claimed keep running.

Thaw it when the problem is over:

```console
$ zorb lane thaw billing-sync
```

## Keepers

```console
$ zorb keepers thumbnails
k_7Qp2  host worker-1  concurrency 4  running 3  last heartbeat 4s ago
k_9Lm0  host worker-2  concurrency 4  running 4  last heartbeat 11s ago
```

### Draining a keeper

To stop a keeper without interrupting the pulses it's running, drain it:

```console
$ zorb drain k_7Qp2 --grace 30
k_7Qp2 stopped claiming, waiting for 3 pulses...
k_7Qp2 drained
```

A draining keeper stops claiming new pulses, finishes the ones it has, and exits. `--grace` is how many seconds to wait before giving up on running pulses; they're then handed back to the lane and the attempt doesn't count. The default grace is 30 seconds.

Use this before deploying new keeper code, or after changing keeper settings.

## Tokens

```console
$ zorb token create --lane thumbnails --kind lane
$ zorb token create --lane thumbnails --kind keeper
$ zorb token list --lane thumbnails
$ zorb token rotate zl_4hT9wQe2...
$ zorb token revoke zl_4hT9wQe2...
```

## Watching and debugging

| Command | Does |
|---|---|
| `zorb tail <lane>` | Show pulses as they're emitted, claimed and acked |
| `zorb pulse show <pulse id>` | Show one pulse's payload and attempts |
| `zorb ledger <lane> --since 1h` | Show the Ledger for a time range |
| `zorb crypt list <lane>` | Show failed pulses |
| `zorb crypt replay <lane>` | Send failed pulses back to the lane |

## Exit codes

`zorb` exits with 0 on success, 1 for a Zorbit error (the `ZB-` code is printed), 2 for a bad command line, and 3 if it couldn't reach Zorbit.
