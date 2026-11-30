# Authentication and Limits

## Tokens

Every request to Zorbit needs a token, sent as `Authorization: Bearer <token>` (the SDK does this for you). Tokens belong to one lane and come in two kinds.

| Kind | Prefix | Can |
|---|---|---|
| Lane token | `zl_` | emit pulses, create and change tides, read the Ledger |
| Keeper token | `zk_` | claim pulses, ack them, send heartbeats |

The split is deliberate. Your web app only ever needs to emit work, so give it a lane token; if it leaks, nobody can use it to read or steal pulses. Your workers need a keeper token, which can take work but can't create it.

Using the wrong kind returns ZB-403. For example, `zorbit.Keeper` with a `zl_` token fails as soon as it tries to claim.

Team admins can also create an **admin token** (prefix `za_`) with `zorb token create --kind admin`. Admin tokens can do everything on every lane, so keep them out of applications and use them only for scripts and CI.

## Rotating tokens

Rotate a token when someone leaves the team or you think it leaked:

```console
$ zorb token rotate zl_4hT9wQe2...
New token: zl_P0c3Ra8s...
The old token keeps working for 20 minutes.
```

The old token keeps working for 20 minutes after rotation, so you can deploy the new one without downtime. To stop the old one immediately, use `zorb token revoke` instead.

## Rate limits

Each lane has a budget of pulses per minute:

* **Free**: 240 pulses per minute per lane
* **Studio**: 3000 pulses per minute per lane

The budget counts emitted pulses, including delayed pulses and pulses emitted by tides. Replaying pulses from the Crypt doesn't count. Claims and acks aren't limited.

Every emit response includes two headers:

* `X-Zorbit-Budget`: how many more pulses you can emit this minute
* `X-Zorbit-Budget-Reset`: seconds until the budget refills

The SDK exposes them on the returned pulse as `pulse.budget` and `pulse.budget_reset`.

When the budget runs out, emits fail with ZB-429 until it refills. The SDK doesn't retry ZB-429 automatically, because retrying in a tight loop only makes it worse. Back off for `budget_reset` seconds, or batch your work into fewer pulses.

## Emitting the same work twice

Networks fail in confusing ways: your app can emit a pulse, lose the response, and emit it again. To make that safe, give the pulse a **once key**:

```python
client.emit("billing-sync", {"invoice": "inv_2291"}, once="invoice-inv_2291")
```

If another pulse with the same once key was emitted to the same lane in the last **6 hours**, the emit is rejected with ZB-409 and the response contains the original pulse's ID. After 6 hours the key is forgotten and can be used again.

Once keys are per lane: the same key in two different lanes doesn't conflict.

## Other limits

| Limit | Value |
|---|---|
| Payload size | 256 KB |
| Longest delay | 35 days |
| Tides per lane | 50 |
| Shortest `@every` interval | 30 seconds |
| Lane name length | 3 to 40 characters |
