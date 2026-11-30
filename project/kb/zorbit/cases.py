"""Test questions for the Zorbit docs in kb/zorbit/corpus/.

Zorbit is a made-up product, so Gemini can't have seen its docs while training:
without them it can only guess. Each question has keywords, any one of which a
correct answer should contain (case doesn't matter). They're mostly values that
are only in the docs, so a guess is unlikely to include them by chance.
"""

CASES = [
    ("How do I install the Zorbit Python library?", ("zorbit-sdk",)),
    ("How do I get the zorb command line tool?", ("zorbit-sdk[cli]",)),
    ("What's the largest payload a single pulse can carry?", ("256 kb", "256kb")),
    ("By default, how many pulses can be running at once on one lane?", ("12",)),
    ("How long can a keeper go without a heartbeat before Zorbit treats it as lost?", ("51",)),
    ("How many times will Zorbit try a failing pulse by default?", ("11",)),
    ("How long does Zorbit wait between retries?", ("21",)),
    ("Which kinds of errors get retried automatically?", ("zb-5",)),
    ("Where do pulses end up after running out of retries?", ("crypt",)),
    ("How long are pulses that failed for good kept around?", ("9 days", "nine days")),
    ("I fixed the bug, how do I rerun the pulses that failed for good?", ("crypt replay",)),
    ("What does the error ZB-777 mean?", ("frozen", "freeze")),
    ("How do I make sure the same job isn't processed twice if my app sends it twice?", ("once=", "once key")),
    ("How long does Zorbit remember a once key?", ("6 hours", "six hours")),
    ("How many pulses per minute can a lane take on the free plan?", ("240",)),
    ("How can my code see how much of the rate limit is left?", ("x-zorbit-budget", "pulse.budget")),
    ("How do I set up a job that runs every 90 seconds?", ("@every",)),
    ("What time zone does a schedule use if I don't give one?", ("region", "america/toronto")),
    ("If a paused tide missed some runs, can they run after I resume it?", ("catch_up",)),
    ("What's the difference between a zl_ token and a zk_ token?", ("keeper",)),
    ("After I rotate a token, how long does the old one keep working?", ("20 minutes", "twenty minutes")),
    ("How do I mark a job as done without retrying it when retrying won't help?", ("skip",)),
    ("How do I stop a worker without cutting off the jobs it's running?", ("drain",)),
    ("How do I pause all processing on a lane during an outage?", ("freeze",)),
    ("Which region does Zorbit use if I don't choose one?", ("yul1",)),
]
