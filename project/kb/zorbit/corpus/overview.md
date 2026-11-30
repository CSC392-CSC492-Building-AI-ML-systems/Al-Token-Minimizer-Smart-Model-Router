# Zorbit Overview

Zorbit is a hosted job queue for background work. Your web app hands Zorbit a piece of work, Zorbit stores it, and one of your worker processes picks it up and runs it later. You don't run any queue servers yourself: Zorbit hosts the queues, and you only run the code that does the work.

This page explains the main ideas. If you just want to send your first job, skip to the Quickstart.

## Core concepts

Zorbit uses its own names for things. They map onto ideas you may know from other queues, but the details differ, so it's worth reading this section once.

### Lanes

A **lane** is a named queue. Every job belongs to exactly one lane. Most teams have one lane per kind of work, for example `thumbnails`, `emails` and `billing-sync`.

Lane names are lowercase, between 3 and 40 characters, and may contain letters, digits and hyphens. Underscores are not allowed, so `billing_sync` is rejected with error ZB-400.

Each lane has its own settings, such as how many jobs can run at once (see Configuration) and its rate-limit budget (see Authentication and Limits).

### Pulses

A **pulse** is a single job: a JSON payload plus some metadata. You *emit* a pulse into a lane, and a keeper later *claims* it, runs it and *acks* it when it's done.

Pulse IDs start with `pl_`, for example `pl_8fK2mQ`. A pulse payload can be at most 256 KB of JSON. Anything bigger is rejected with ZB-413, and the usual fix is to upload the large data somewhere else (for example object storage) and put only a reference in the pulse.

### Keepers

A **keeper** is one of your worker processes. It connects to Zorbit, claims pulses from one or more lanes and runs your handler function for each one. You can run as many keepers as you like, on any machine that can reach Zorbit over HTTPS.

Keepers send a heartbeat while they work, so Zorbit can tell a slow keeper from a dead one. The heartbeat settings are covered in Configuration.

### The Crypt

When a pulse fails on every attempt it is allowed, it is moved to the lane's **Crypt**. The Crypt is Zorbit's dead-letter store: nothing in it is retried automatically, but you can look at what's there and replay pulses once you've fixed the problem. See Retries and Errors.

### Tides

A **tide** is a recurring schedule that emits a pulse on its own, for example every night at 02:00 or every 90 seconds. Tides replace cron jobs that only exist to enqueue work. See Scheduling.

### The Ledger

The **Ledger** is the audit log for a lane. It records who emitted each pulse, which keeper ran it, every attempt and the final result. The Ledger is for auditing and debugging, not for replaying work; use the Crypt for that.

## Plans

Zorbit has two plans.

| | Free | Studio |
|---|---|---|
| Lanes | 3 | unlimited |
| Pulses per minute, per lane | 240 | 3000 |
| Ledger history | 30 days | 400 days |
| Support | community forum | email, next business day |

Crypt retention is the same on both plans; see Retries and Errors.

## Regions

Zorbit runs in three regions:

* `yul1`: Montreal, Canada
* `fra2`: Frankfurt, Germany
* `syd3`: Sydney, Australia

If you don't choose a region, clients and the CLI use `yul1`. A lane lives in one region, and pulses never leave it. To choose another region, set `region` in `zorbit.toml`, pass `region=` to the client, or set the `ZORBIT_REGION` environment variable.

## What Zorbit is not

Zorbit is not a message bus. A pulse goes to exactly one keeper, never to several subscribers. If you need fan-out, emit one pulse per consumer lane.

Zorbit also doesn't guarantee ordering. Pulses in a lane are usually claimed in the order they were emitted, but retries, delays and multiple keepers mean you shouldn't depend on it.
