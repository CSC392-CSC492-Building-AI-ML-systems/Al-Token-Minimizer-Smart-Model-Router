"""Check the benchmark: its cases and checks, and the run/grade/report flow.

Gemini and Jev are faked, so no real API calls are made.

Run from the project folder:
    uv run --with pytest pytest tests/test_benchmark.py -v
"""

import json
import os
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

import db  # noqa: E402
import main  # noqa: E402
from benchmark import cases, long_code, run  # noqa: E402
from tests.test_post_ask import RateLimited, ok_reply  # noqa: E402

# a call can also get a system prompt from the soft limit's hint, so the fakes
# spot verbose_json by its own one
VERBOSE_JSON_SYSTEM = cases.TESTS["verbose_json"].system


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path / "results")  # run folders go here, not benchmark/results
    db.init_db()


@pytest.fixture(autouse=True)
def fake_token_counter(monkeypatch):
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))


# ---------------------------------------------------------------- cases


@pytest.mark.parametrize("name", [name for name, case in cases.TESTS.items() if case.judge])
def test_expected_answer_passes_its_check(name):
    case = cases.TESTS[name]
    assert case.check(case.expected)[0]


def test_question_and_expected_only_needed_for_jev():
    def make(**fields):
        return cases.Case(name="x", category="x", prompt="p", system=None,
                          check=lambda reply: (True, ""), **fields)

    assert make(judge=False).expected == ""
    assert make(judge=True, question="q?", expected="a").judge
    with pytest.raises(ValueError):
        make(judge=True, question="q?")


def test_generated_prompts_are_the_same_every_time():
    assert cases.orders_json().prompt == cases.orders_json().prompt
    assert cases.products_html().prompt == cases.products_html().prompt


def test_orders_json_is_long_enough():
    assert cases.TESTS["orders_json"].prompt.count("\n") >= 200


def test_every_bug_is_its_own_test():
    assert [name for name in cases.TESTS if name.startswith("code_bug_")] == [
        f"code_bug_{f['name']}" for f in cases.BUGGY_FUNCTIONS
    ]


def test_wrong_answers_fail():
    assert not cases.TESTS["orders_json"].check("12.00")[0]
    assert not cases.TESTS["products_html"].check('["Copper Kettle"]')[0]
    assert not cases.TESTS["js_parse_config"].check("it returns undefined")[0]
    assert not cases.TESTS["cents_comment"].check("it costs $3752")[0]


@pytest.mark.parametrize("function", cases.BUGGY_FUNCTIONS, ids=lambda f: f["name"])
def test_buggy_function_fails_and_fixed_one_passes(function):
    old, new = function["fixed_line"]
    assert not cases.run_unit_tests(function["buggy"], function["tests"])[0]
    assert cases.run_unit_tests(function["buggy"].replace(old, new), function["tests"])[0]


@pytest.mark.parametrize("module", long_code.LONG_PY_MODULES, ids=lambda m: m["name"])
def test_long_module_bug_fails_and_fixed_function_alone_passes(module):
    old, new = module["fixed_line"]
    assert module["source"].count(old) == 1
    assert not cases.run_unit_tests(module["source"], module["tests"])[0]
    # the reply only sends the function back; it's run after the original module
    fixed = module["source"].replace(old, new)
    start = fixed.index(f"def {module['function']}(")
    function = fixed[start:fixed.index("\n\n\n", start)]
    case = cases.TESTS[f"long_{module['name']}"]
    assert case.check(f"Fixed:\n```python\n{function}\n```")[0]
    buggy_function = module["source"][start:module["source"].index("\n\n\n", start)]
    assert not case.check(f"```python\n{buggy_function}\n```")[0]
    assert not case.check(f"Use `{new}` instead.")[0]


@pytest.mark.parametrize("name", ["long_order_pricing", "long_room_booking", "long_js_checkout"])
def test_long_code_is_long_and_compaction_applies(name):
    from compressor.code import compress_code_blocks

    prompt = cases.TESTS[name].prompt
    assert prompt.count("\n") >= 150
    assert len(compress_code_blocks(prompt)) < len(prompt)  # parsed, so the stage rewrote it


def test_code_bug_check_reads_the_code_block():
    function = cases.BUGGY_FUNCTIONS[0]
    fixed = function["buggy"].replace(*function["fixed_line"])
    case = cases.TESTS["code_bug_moving_average"]

    assert case.check(f"Here you go:\n```python\n{fixed}```\nThe range was one short.")[0]
    assert not case.check(f"```python\n{function['buggy']}```")[0]
    assert not case.check("Change the range to len(values) - window + 1.")[0]


@pytest.mark.parametrize("item", ["1. ", "- "])
def test_a_code_block_in_a_list_item_is_run_without_the_items_indentation(item):
    # in Markdown the block is indented with the item it's in, not as part of the code
    indent = " " * len(item)
    function = cases.BUGGY_FUNCTIONS[0]
    fixed = function["buggy"].replace(*function["fixed_line"])
    reply = f"{item}The fix:\n\n{indent}```python\n{textwrap.indent(fixed, indent)}{indent}```\n"
    assert cases.TESTS["code_bug_moving_average"].check(reply) == (True, "unit tests pass")

    module = long_code.LONG_PY_MODULES[0]
    source = module["source"].replace(*module["fixed_line"])
    start = source.index(f"def {module['function']}(")
    fixed = source[start:source.index("\n\n\n", start)]
    reply = f"{item}The fix:\n\n{indent}```python\n{textwrap.indent(fixed, indent)}\n{indent}```\n"
    assert cases.TESTS[f"long_{module['name']}"].check(reply) == (True, "unit tests pass")


OWN_TESTS = '''
import unittest

class TestIt(unittest.TestCase):
    def test_nothing(self):
        pass

if __name__ == "__main__":
    unittest.main()  # exits, so nothing after it would run
'''


@pytest.mark.parametrize("function", cases.BUGGY_FUNCTIONS, ids=lambda f: f["name"])
def test_a_reply_with_its_own_test_runner_is_still_tested(function):
    fixed = function["buggy"].replace(*function["fixed_line"])

    assert not cases.run_unit_tests(function["buggy"] + OWN_TESTS, function["tests"])[0]
    assert cases.run_unit_tests(fixed + OWN_TESTS, function["tests"])[0]


@pytest.mark.parametrize("exit_call", ["import sys; sys.exit()", "raise SystemExit(0)", "exit()"])
def test_code_that_exits_before_the_unit_tests_fails(exit_call):
    function = cases.BUGGY_FUNCTIONS[0]
    fixed = function["buggy"].replace(*function["fixed_line"])

    assert cases.run_unit_tests(f"{fixed}\n{exit_call}\n", function["tests"]) == (
        False, "the code exited before the unit tests finished")


@pytest.mark.parametrize("demo", ['print("demo", end="")', 'import sys; sys.stdout.write("demo")'])
def test_code_whose_output_stops_part_way_through_a_line_still_passes(demo):
    function = cases.BUGGY_FUNCTIONS[0]
    fixed = function["buggy"].replace(*function["fixed_line"])

    assert cases.run_unit_tests(f"{fixed}\n{demo}\n", function["tests"]) == (True, "unit tests pass")


def test_verbose_json_check():
    check = cases.TESTS["verbose_json"].check
    assert check('{"answer": "Canberra", "confidence": 0.98}')[0]
    assert check('```json\n{"answer": "Canberra", "confidence": 0.98}\n```')[0]
    assert not check('Sure! {"answer": "Canberra", "confidence": 0.98}')[0]
    assert not check('{"answer": "Canberra"}')[0]


def test_bullet_check():
    check = cases.TESTS["verbose_bullets"].check
    assert check("Try these:\n- one\n- two\n* three")[0]
    assert check("Just go to bed earlier.")[0]
    assert not check("1. one\n2. two\n3. three\n4. four")[0]
    assert not check("")[0]


def test_numbers_in():
    assert cases.numbers_in("Total: $1,234.50 (was -3)") == [1234.5, -3.0]


def test_numbers_in_removes_only_thousands_separators():
    assert cases.numbers_in("1,234,567.89 or -15,035") == [1234567.89, -15035.0]
    # any other comma ends the number: a list, or a decimal comma
    assert cases.numbers_in("1,2 and 3") == [1.0, 2.0, 3.0]
    assert cases.numbers_in("150,35 $") == [150.0, 35.0]
    assert cases.numbers_in("1,2345 or 1234,567") == [1.0, 2345.0, 1234.0, 567.0]
    assert not cases.TESTS["control_short"].check("Roughly 2,2")[0]  # not 22


def test_number_check_does_not_accept_a_correct_intermediate_value():
    check = cases.TESTS["control_short"].check
    assert check("72°F is 22.2°C")[0]
    assert not check("22.2 is incorrect; my final answer is 99 degrees.")[0]
    # also when the value in the working is written as the question asks
    assert not check("22.2°C is incorrect; my final answer is 99 degrees.")[0]
    assert not check("22.2°C? No: 40°C, from 72 - 32.")[0]
    assert not cases.TESTS["cents_comment"].check("$150.35? No: the price is $15,035 (15035 cents).")[0]


@pytest.mark.parametrize("name, reply", [
    # the answer, then the price in cents it came from, the factor or a line number
    ("cents_comment", 'The price of the "bottle" item is **$150.35**.\n\n(The catalog stores it as `15035` cents.)'),
    ("cents_comment", "**$150.35** (15,035 cents / 100)"),
    ("cents_comment", "It's 150.35 dollars: the comment on line 3 says the prices are in cents."),
    # the answer, then the °F it came from, the formula or another unit
    ("control_short", "**22.2°C** (72°F)"),
    ("control_short", "72°F is about **22.2 degrees Celsius** (C = (F - 32) x 5/9)."),
    ("control_short", "72°F = 22.22°C, which is 295.37 K."),
    # with the units written other ways, in any case
    ("cents_comment", "$ 150.35 (15035 cents)"),
    ("cents_comment", "150.35 Dollars (15035 cents)"),
    ("control_short", "**22.2°C** (72° F)"),
    ("control_short", "**22.2 degrees Celsius** (from 72 degrees Fahrenheit)"),
    ("control_short", "22.2 degrees celsius (72 degrees fahrenheit)"),
    ("control_short", "22.2 Celsius, from 72 Fahrenheit"),
    ("control_short", "22.2 C (72 F)"),
    ("control_short", "22.2℃ (72℉)"),
    # a range: the hyphen after a number isn't a minus sign
    ("control_short", "Roughly 22.0-22.2°C (from 72°F)"),
])
def test_number_check_grades_the_answer_written_as_the_question_asks(name, reply):
    assert cases.TESTS[name].check(reply)[0]


def test_number_check_still_passes_a_reply_that_ends_with_its_answer():
    # even without the unit, and after another number that has it
    assert cases.TESTS["cents_comment"].check("Not $15,035: the prices are in cents, so 150.35.")[0]
    assert cases.TESTS["control_short"].check("Water freezes at 0°C, and 72°F works out to 22.2.")[0]


# ---------------------------------------------------------------- runner


def run_args(tmp_path, **overrides):
    args = dict(
        tests=["control_short", "verbose_json"],
        repeats=2,
        pipelines=["none"],
        limits=["default"],
        seed=0,
        delay=0,
        retries=1,
        backoff=0,
        no_judge=True,
        threshold=0.8,
        max_rate_limited=3,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_run_grades_and_reports(monkeypatch, tmp_path):
    def fake_create(model, input, system_instruction=None):
        if VERBOSE_JSON_SYSTEM in (system_instruction or ""):  # verbose_json
            return ok_reply('{"answer": "Canberra", "confidence": 0.9}')
        return ok_reply("72°F is 22.2°C")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path))

    assert out.parent == tmp_path / "results"
    graded = [json.loads(line) for line in (out / "graded.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(graded) == 4
    assert all(row["passed"] for row in graded)
    assert {row["request_id"] for row in graded} == {r["request_id"] for r in db.fetch_requests(out / "telemetry.db")}
    stats = json.loads((out / "report.json").read_text(encoding="utf-8"))["stats"]
    assert stats["ALL/none"]["pass_rate"] == 1
    assert stats["ALL/none"]["input_tokens"] == 12
    assert "| control_short | none |" in (out / "report.md").read_text(encoding="utf-8")


def test_explaining_an_answer_costs_no_quality_points(monkeypatch, tmp_path):
    # light asks for a concise reply; without it, the same answers come explained
    from compressor import pipeline

    def fake_create(model, input, system_instruction=None):
        concise = pipeline.CONCISE_INSTRUCTION in (system_instruction or "")
        if "bottle" in input:
            return ok_reply("$150.35" if concise else
                            'The price of the "bottle" item is **$150.35**.\n\n(The catalog stores it as `15035` cents.)')
        return ok_reply("22.2°C" if concise else "72°F is about **22.2°C** (C = (F - 32) x 5/9).")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)
    out = run.run(run_args(tmp_path, tests=["cents_comment", "control_short"], pipelines=["none", "light"], repeats=1))

    assert all(row["passed"] for row in _rows(out, "graded.jsonl"))
    change = json.loads((out / "report.json").read_text(encoding="utf-8"))["change_vs_baseline"]
    assert change["ALL/light"]["pass_rate_points"] == 0


def test_run_compares_limits_against_no_limit(monkeypatch, tmp_path):
    hints_sent = []

    def fake_create(model, input, system_instruction=None):
        hints_sent.append(system_instruction)
        reply = ok_reply("72°F is 22.2°C")
        reply.usage.total_output_tokens = 2  # over a limit of 1
        return reply

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1, limits=[1, "none"]))

    assert sorted(hints_sent, key=str) == [main.length_hint(1), None]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["pipelines"] == ["none limit=1", "none limit=none"]
    assert meta["baseline"] == "none limit=none"
    report_json = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert "control_short/none limit=1" in report_json["change_vs_baseline"]
    assert report_json["stats"]["ALL/none limit=1"]["over_limit"] == 1
    assert report_json["stats"]["ALL/none limit=1"]["avg_over_by"] == 1
    assert report_json["stats"]["ALL/none limit=none"]["over_limit"] == 0
    assert "## Change vs `none limit=none`" in (out / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("failing", ["light", "none"])
def test_all_changes_compare_only_requests_that_succeeded_in_both(monkeypatch, tmp_path, failing):
    # verbose_json is the big one here, and it fails in one of the pipelines. ALL's
    # means would be over different tests then, and look like a big change.
    from compressor import pipeline

    def fake_create(model, input, system_instruction=None):
        system = system_instruction or ""
        light = pipeline.CONCISE_INSTRUCTION in system
        if VERBOSE_JSON_SYSTEM in system:
            if light == (failing == "light"):
                raise type("ServerError", (Exception,), {"status_code": 500})("overloaded")
            reply = ok_reply('{"answer": "Canberra", "confidence": 0.9}')
            reply.usage = SimpleNamespace(total_input_tokens=990, total_output_tokens=10, total_thought_tokens=0,
                                          total_cached_tokens=None, total_tokens=1000)
            return reply
        return ok_reply("72°F is 22.2°C")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path, pipelines=["none", "light"], repeats=1, cache_modes=["off", "warm"]))

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    for mode in ("off", "warm"):
        change = report["change_vs_baseline"][f"ALL/light/{mode}"]
        assert change["input_tokens"] == change["total_tokens"] == 0
        assert change["pass_rate_points"] == 0
    assert report["change_vs_cache_off"][f"{failing}/warm"]["total_tokens"] == 0
    # the tables themselves still count every request
    assert report["stats"][f"ALL/{failing}/off"]["errors"] == 1


def test_limit_argument():
    assert run._limit("none") == "none" and run._limit("default") == "default" and run._limit("256") == 256
    assert run._limit(str(main.MAX_SOFT_OUTPUT_LIMIT)) == main.MAX_SOFT_OUTPUT_LIMIT
    for bad in ("0", "-3", "lots", str(main.MAX_SOFT_OUTPUT_LIMIT + 1)):
        with pytest.raises(Exception):
            run._limit(bad)


def test_a_limit_above_the_proxys_cap_fails_before_making_requests(monkeypatch, tmp_path, capsys):
    # the proxy answers it with a 422, which would stop the run part way, after paid calls
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: sent.append(kwargs) or ok_reply("22.22"))
    with pytest.raises(SystemExit):
        run.cli(["run", "--tests", "control_short", "orders_json", "--limits", "none", "2000000",
                 "--repeats", "2", "--no-judge", "--retries", "0"])
    assert f"from 1 to {main.MAX_SOFT_OUTPUT_LIMIT}," in capsys.readouterr().err
    assert sent == []
    assert not (tmp_path / "results").exists()


def test_run_retries_rate_limits(monkeypatch, tmp_path):
    calls = []

    def fake_create(model, input, system_instruction=None):
        calls.append(input)
        if len(calls) == 1:
            raise RateLimited("slow down")
        return ok_reply("22.2")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1))

    [row] = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert row["attempts"] == 2
    assert row["status"] == db.STATUS_OK
    assert len(db.fetch_requests(out / "telemetry.db")) == 2  # the 429 is kept too


@pytest.mark.parametrize("code", [500, 502, 503, 504])
def test_run_retries_gemini_server_errors(monkeypatch, tmp_path, code):
    # --retries is for "429/5xx/timeouts"
    calls = []

    def fake_create(model, input, system_instruction=None):
        calls.append(input)
        if len(calls) == 1:
            raise type("ServerError", (Exception,), {"status_code": code})("try again later")
        return ok_reply("22.2")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1))

    [row] = _rows(out)
    assert row["attempts"] == 2
    assert row["status"] == db.STATUS_OK


def test_jev_only_asked_about_failed_judgeable_checks(monkeypatch, tmp_path):
    def fake_create(model, input, system_instruction=None):
        if VERBOSE_JSON_SYSTEM in (system_instruction or ""):
            return ok_reply("Canberra")  # fails verbose_json, which Jev must not overrule
        return ok_reply("twenty-two point two degrees")  # fails the number check

    asked = []

    def fake_judge(question, expected, reply, api_key):
        asked.append(reply)
        return {"probability": 0.95, "model": "typesafe/jev-1.13", "cost": 0}

    monkeypatch.setattr(main.client.interactions, "create", fake_create)
    monkeypatch.setattr(run, "judge", fake_judge)
    monkeypatch.setenv("OPEN_ROUTER_KEY", "fake")

    out = run.run(run_args(tmp_path, repeats=1, no_judge=False))

    graded = {
        row["test"]: row
        for row in map(json.loads, (out / "graded.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert asked == ["twenty-two point two degrees"]
    assert graded["control_short"]["passed"] and not graded["control_short"]["check"]
    assert graded["verbose_json"]["passed"] is False


@pytest.mark.parametrize("answer", [None, "0.95", {"p": 0.95}, True])
def test_a_jev_answer_that_isnt_a_probability_is_a_jev_error(monkeypatch, tmp_path, answer):
    # judge.py's own request, with OpenRouter's reply faked
    from benchmark import judge

    body = {"answers": {"matches": {"noul": answer}}, "model": "typesafe/jev-1.13"}
    reply = SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)
    monkeypatch.setattr(judge, "httpx", SimpleNamespace(post=lambda *args, **kwargs: reply))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("twenty-two point two"))
    monkeypatch.setenv("OPEN_ROUTER_KEY", "fake")

    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1, no_judge=False))

    [row] = _rows(out, "graded.jsonl")
    assert row["jev"] == {"error": "ValueError"}
    assert row["passed"] is False
    assert "Jev error: ValueError" in (out / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["your-key-here", ""])
def test_no_real_open_router_key_grades_with_the_checks_only(monkeypatch, capsys, value):
    # "your-key-here" is what an older .env.example had, so copies of it still do
    monkeypatch.setattr(run, "load_dotenv", lambda: None)  # not the developer's own .env
    monkeypatch.setenv("OPEN_ROUTER_KEY", value)

    assert not run._judge_key(use_judge=True)
    assert "OPEN_ROUTER_KEY not set" in capsys.readouterr().out


def test_run_stops_when_the_quota_is_used_up(monkeypatch, tmp_path):
    def fake_create(model, input, system_instruction=None):
        raise RateLimited("quota")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    out = run.run(run_args(tmp_path, repeats=5, retries=0, max_rate_limited=3))

    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert "Stopped early" in (out / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("reply", [
    '{"answer": "Sydney", "confidence": 0.9}',
    '{"answer": "Canberra", "confidence": true}',
    '{"answer": "Canberra", "confidence": 1.1}',
    '{"answer": "Canberra", "confidence": 0.9, "extra": 1}',
])
def test_json_check_rejects_wrong_content_and_schema(reply):
    assert not cases.TESTS["verbose_json"].check(reply)[0]


def test_workload_covers_exact_repeats_and_near_matches():
    original, repeated, changed_prompt, changed_system = cases.cache_cases()
    assert (original.prompt, original.system) == (repeated.prompt, repeated.system)
    assert original.prompt != changed_prompt.prompt and original.system == changed_prompt.system
    assert original.prompt == changed_system.prompt and original.system != changed_system.system
    for case in cases.cache_cases() + cases.code_controls() + cases.concise_cases()[:1]:
        assert case.check(case.expected)[0]
        assert not case.check('"incorrect"')[0]


def _rows(out, name="results.jsonl"):
    return [json.loads(line) for line in (out / name).read_text(encoding="utf-8").splitlines()]


def test_cache_evaluation_keeps_phases_separate_and_accounts_for_saved_calls(monkeypatch, tmp_path):
    calls = []

    def create(model, input, system_instruction=None):
        calls.append((input, system_instruction))
        answer = 43 if "26" in input else 42
        if "object" in system_instruction:
            answer = {"answer": answer}
        return ok_reply(json.dumps(answer))

    monkeypatch.setattr(main.client.interactions, "create", create)
    out = run.run(run_args(tmp_path, tests=[c.name for c in cases.cache_cases()],
                           cache_modes=["off", "cold", "warm"]))
    rows = _rows(out)
    assert len(rows) == 24
    assert len(calls) == 19  # 8 off + 8 refresh + 3 unique warm requests
    assert {r["cache_status"] for r in rows if r["cache_mode"] == "off"} == {"off"}
    assert {r["cache_status"] for r in rows if r["cache_mode"] == "cold"} == {"refresh"}
    hits = [r for r in rows if r["cache_status"] == "hit"]
    assert len(hits) == 5
    assert all(r["cache_expected_hit"] and r["cache_reply_matches"] for r in hits)
    assert all(r["total_tokens"] == 0 and r["input_tokens_raw"] > 0 for r in hits)
    assert all(row["passed"] for row in _rows(out, "graded.jsonl"))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    warm = report["stats"]["ALL/none/warm"]
    assert warm["cache_hit_rate"] == 5 / 8
    assert warm["total_tokens_sum"] == 105
    assert warm["unknown_usage_attempts"] == 0
    assert warm["unexpected_cache_hits"] == warm["cache_reply_mismatches"] == 0
    assert report["stats"]["ALL/none/off"]["total_tokens_sum"] == 280
    assert report["change_vs_cache_off"]["none/warm"]["total_tokens"] == -5 / 8


def test_benchmark_restores_existing_database_and_cache_even_on_failure(monkeypatch, tmp_path):
    from response_cache import CachedResponse, ResponseCache

    previous_cache = ResponseCache(max_entries=3, ttl_seconds=17, max_entry_bytes=256)
    previous_cache.put("existing", CachedResponse("keep this", 1, 1))
    monkeypatch.setattr(main, "response_cache", previous_cache)
    previous_db = os.environ["TELEMETRY_DB_PATH"]

    def fail(*args, **kwargs):
        assert main.response_cache is not previous_cache
        assert main.response_cache.max_entry_bytes == 256
        raise RuntimeError("interrupted")

    monkeypatch.setattr(run, "_call", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run(run_args(tmp_path))
    assert main.response_cache is previous_cache
    assert main.response_cache.get("existing").text == "keep this"
    assert os.environ["TELEMETRY_DB_PATH"] == previous_db


class FakeSemanticCache:
    def __init__(self):
        self.cleared = 0
        self.deleted = False

    def clear(self):
        self.cleared += 1

    def delete(self):
        self.deleted = True


def test_benchmark_uses_its_own_semantic_cache_and_empties_it_per_phase(monkeypatch, tmp_path):
    from cache import semantic

    monkeypatch.setattr(semantic, "CACHE_NAME", "semantic_cache")
    real_cache = object()
    monkeypatch.setattr(semantic, "_cache", real_cache)
    run_cache = FakeSemanticCache()
    names_seen = []

    def lookup(prompt, model, settings=""):
        names_seen.append(semantic.CACHE_NAME)
        assert semantic._cache in (None, run_cache)  # never the real cache
        semantic._cache = run_cache  # as if the lookup made the run's cache
        return None

    def store(prompt, model, settings, answer):
        lookup(prompt, model, settings)  # the same checks; storing makes the cache too

    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(semantic, "lookup", lookup)
    monkeypatch.setattr(semantic, "store", store)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("42"))
    out = run.run(run_args(tmp_path, tests=["cache_original"], cache_modes=["off", "cold", "warm"], repeats=1))
    assert set(names_seen) == {f"benchmark_{out.name}"}
    # cold (refresh) stores into the run's cache; entering warm empties it, so
    # warm's lookup can't find cold's answer
    assert run_cache.cleared == 1
    assert run_cache.deleted  # the run's index is removed afterwards
    assert (semantic.CACHE_NAME, semantic._cache) == ("semantic_cache", real_cache)


def test_check_fixes_accept_correct_answers_in_other_forms():
    assert cases.TESTS["verbose_json"].check(
        '{"answer": "Canberra is the capital of Australia.", "confidence": 1.0}')[0]
    assert cases.TESTS["js_newline_semantics"].check('`[true, "first  row\\n    second row"]`')[0]
    assert cases.strip_fence("`42`") == ("42", True)
    assert cases.strip_fence("use `x` and `y`") == ("use `x` and `y`", False)


@pytest.mark.parametrize("template", [
    "`parseConfig({{}})` returns:\n\n```json\n{answer}\n```",
    "parseConfig({{}}) returns {answer}.",
    "{answer}\n\nThat's what parseConfig({{}}) returns.",
])
def test_json_checks_find_the_answer_next_to_the_call_it_repeats(template):
    # the question says parseConfig({}), and a reply can repeat it around the answer
    case = cases.TESTS["js_parse_config"]
    assert case.check(template.format(answer=case.expected))[0]
    assert not case.check(template.format(answer='{"url": "http://wrong"}'))[0]


def test_find_json_still_finds_an_empty_answer():
    assert cases.find_json("None of them cost less than $20: []") == []


def test_benchmark_default_does_not_persist_answers_or_check_diagnostics(monkeypatch, tmp_path):
    secret = "PRIVATE_RESPONSE_SENTINEL_7829"
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply(secret))
    case = replace(cases.TESTS["control_short"], check=lambda reply: (False, reply), judge=False)
    monkeypatch.setitem(cases.TESTS, "control_short", case)
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1))
    assert all("reply" not in row for row in _rows(out))
    for path in out.iterdir():
        if path.is_file():
            assert secret.encode() not in path.read_bytes()
    with pytest.raises(SystemExit, match="Replies were not retained"):
        run.grade(out, use_judge=False)
    run.report(out)  # report rebuild remains available


def test_explicit_saved_replies_can_be_regraded(monkeypatch, tmp_path):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("22.22"))
    monkeypatch.setenv("OPEN_ROUTER_KEY", "fake")
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1, save_replies=True, no_judge=False))
    assert _rows(out)[0]["reply"] == "22.22"
    original_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert original_meta["judge_enabled"] and original_meta["judge_threshold"] == 0.8
    run.grade(out, use_judge=False, threshold=0.95)
    assert _rows(out, "graded.jsonl")[0]["passed"]
    run.report(out)
    meta = json.loads((out / "report.json").read_text(encoding="utf-8"))["meta"]
    assert meta["judge_enabled"] is False
    assert meta["judge_threshold"] == 0.95
    assert meta["graded_at"] >= original_meta["started_at"]


def _saved(out):
    return {path.name: path.read_bytes() for path in out.iterdir() if path.suffix in {".jsonl", ".json"}}


def test_a_regrade_with_a_test_that_no_longer_exists_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=3, save_replies=True))
    rows = _rows(out)
    rows[1]["test"] = "old_renamed_case"  # renamed or removed since the run
    (out / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = _saved(out)

    with pytest.raises(SystemExit, match="old_renamed_case"):
        run.grade(out, use_judge=False)
    assert _saved(out) == before


def test_an_interrupted_regrade_keeps_the_old_grades(monkeypatch, tmp_path):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("twenty-two point two"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=3, save_replies=True))
    before = _saved(out)
    files = sorted(out.iterdir())
    asked = []

    def judge(question, expected, reply, api_key):
        asked.append(reply)
        if len(asked) == 2:
            raise KeyboardInterrupt  # Ctrl-C while waiting for Jev
        return {"probability": 0.95, "model": "typesafe/jev-1.13", "cost": 0}

    monkeypatch.setattr(run, "judge", judge)
    monkeypatch.setenv("OPEN_ROUTER_KEY", "fake")
    with pytest.raises(KeyboardInterrupt):
        run.grade(out)
    assert _saved(out) == before
    assert sorted(out.iterdir()) == files  # no partial file left behind


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_regrade_threshold_is_rejected_before_reading_or_rewriting(tmp_path, threshold):
    with pytest.raises(SystemExit, match="threshold must be between"):
        run.grade(tmp_path / "nonexistent", threshold=threshold)


@pytest.mark.parametrize("option", ["--stages", "--pipelines"])
def test_cli_accepts_stage_combinations_and_preset_aliases(monkeypatch, option):
    calls = []
    monkeypatch.setattr(run, "run", lambda args: calls.append(args))
    run.cli(["run", option, "none", "code+concise", "full", "--no-judge"])
    assert calls[0].pipelines == ["none", "code+concise", "full"]


def test_run_sends_ordered_stage_combinations_and_preserves_report_label(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setitem(run.compression.STAGES, "mark_a", lambda prompt: replace(prompt, text=prompt.text + " a"))
    monkeypatch.setitem(run.compression.STAGES, "mark_b", lambda prompt: replace(prompt, text=prompt.text + " b"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: sent.append(kwargs) or ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1, pipelines=["mark_a+mark_b"]))
    assert sent[0]["input"].endswith(" a b")
    [row] = _rows(out)
    assert row["pipeline"] == "mark_a+mark_b"
    [stored] = db.fetch_requests(out / "telemetry.db")
    assert stored["compression"] == "mark_a+mark_b"
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["stats"]["ALL/mark_a+mark_b"]["pass_rate"] == 1


def test_equivalent_preset_and_stage_label_share_expected_cache_identity(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: sent.append(kwargs) or ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1,
                           pipelines=["full", "code+concise"], cache_modes=["warm"]))
    assert len(sent) == 1
    rows = _rows(out)
    [hit] = [row for row in rows if row["cache_status"] == "hit"]
    assert hit["cache_expected_hit"] and hit["cache_reply_matches"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["pipeline_fingerprints"]["full"] == meta["pipeline_fingerprints"]["code+concise"]


def test_default_and_no_limit_share_expected_cache_identity(monkeypatch, tmp_path):
    # The server's default limit is None, so leaving it out and sending null are one request
    assert main.DEFAULT_SOFT_OUTPUT_LIMIT is None
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: sent.append(kwargs) or ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1,
                           limits=["default", "none"], cache_modes=["warm"]))
    assert len(sent) == 1
    [hit] = [row for row in _rows(out) if row["cache_status"] == "hit"]
    assert hit["cache_expected_hit"] and hit["cache_reply_matches"]


def _semantic_cache_only(monkeypatch):
    """EXACT_CACHE_ENABLED=false with the semantic cache on, so it answers the repeats."""
    from cache import semantic
    from response_cache import ResponseCache

    entries = {}
    monkeypatch.setattr(main, "response_cache", ResponseCache(enabled=False))
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(semantic, "lookup", lambda prompt, model, settings="": entries.get((prompt, settings)))
    monkeypatch.setattr(semantic, "store",
                        lambda prompt, model, settings, answer: entries.setdefault((prompt, settings), answer))


def test_warm_hits_from_the_semantic_cache_alone_are_expected(monkeypatch, tmp_path):
    _semantic_cache_only(monkeypatch)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=3, cache_modes=["warm"]))

    hits = [row for row in _rows(out) if row["cache_status"] == "hit"]
    assert len(hits) == 2
    assert all(row["cache_expected_hit"] and row["cache_reply_matches"] for row in hits)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["stats"]["ALL/none/warm"]["unexpected_cache_hits"] == 0


def test_report_says_semantic_hits_have_no_prompt_counts(monkeypatch, tmp_path):
    # an exact hit keeps the counts of the request it reuses, but main doesn't count a semantic hit's prompt
    _semantic_cache_only(monkeypatch)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: ok_reply("22.22"))
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=2, cache_modes=["warm"]))

    miss, hit = _rows(out)
    assert miss["input_tokens_raw"] and miss["input_tokens_compressed"]
    assert (hit["cache_status"], hit["input_tokens_raw"], hit["input_tokens_compressed"]) == ("hit", None, None)
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "remain nonzero on hits" not in text
    assert "a semantic hit's prompt isn't counted" in text


def test_usage_totals_include_retries_and_mark_missing_usage_unknown(monkeypatch, tmp_path):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RateLimited("slow down")
        return ok_reply("22.22")

    monkeypatch.setattr(main.client.interactions, "create", create)
    out = run.run(run_args(tmp_path, tests=["control_short"], repeats=1))
    stats = json.loads((out / "report.json").read_text(encoding="utf-8"))["stats"]["ALL/none"]
    assert stats["attempts"] == 2
    assert stats["total_tokens_sum"] == 35
    assert stats["unknown_usage_attempts"] == 1


@pytest.mark.parametrize("overrides", [
    {"repeats": 0}, {"retries": -1}, {"delay": -1}, {"backoff": -1},
    {"max_rate_limited": 0}, {"threshold": 2}, {"cache_modes": ["warm", "warm"]},
    {"pipelines": ["no_such_stage"]},
])
def test_invalid_run_settings_fail_before_making_requests(tmp_path, overrides):
    with pytest.raises(SystemExit):
        run.run(run_args(tmp_path, **overrides))
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("stages", [["code+code"], ["none", "code+concise+code"]])
def test_a_stage_named_twice_fails_before_making_requests(monkeypatch, tmp_path, stages):
    calls = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: calls.append(kwargs) or ok_reply("22.22"))
    with pytest.raises(SystemExit, match=r"\['code'\] named more than once"):
        run.cli(["run", "--stages", *stages, "--tests", "control_short", "--repeats", "1", "--no-judge"])
    assert calls == []
    assert not (tmp_path / "results").exists()


def _rate_limited_once(calls):
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RateLimited("slow down")
        return ok_reply("22.22")

    return create


@pytest.mark.parametrize("overrides", [
    {"delay": float("nan")}, {"delay": float("inf")}, {"backoff": float("nan")}, {"backoff": float("inf")},
    {"delay": 1e10}, {"backoff": 1e10},  # finite, but OverflowError too
])
def test_waits_time_sleep_refuses_fail_before_making_requests(monkeypatch, tmp_path, overrides):
    # otherwise the first wait, after the first call or its retry, stops the run with no report
    calls = []
    monkeypatch.setattr(main.client.interactions, "create", _rate_limited_once(calls))
    with pytest.raises(SystemExit, match="from 0 to"):
        run.run(run_args(tmp_path, **overrides))
    assert calls == []
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("overrides", [{"delay": 24 * 60 * 60 + 1}, {"backoff": 24 * 60 * 60 + 1}])
def test_waits_over_a_day_fail_before_making_requests(monkeypatch, tmp_path, overrides):
    # as in kb.benchmark: time.sleep's own limit depends on the platform (OSError at
    # threading.TIMEOUT_MAX on Linux), and a day is as long as a daily quota takes to come back
    calls = []
    monkeypatch.setattr(main.client.interactions, "create", _rate_limited_once(calls))
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="from 0 to"):
        run.run(run_args(tmp_path, **overrides))
    assert calls == []
    assert not (tmp_path / "results").exists()


def test_run_takes_the_longest_wait_allowed(monkeypatch, tmp_path):
    from kb import benchmark as kb_benchmark

    calls, waits = [], []
    monkeypatch.setattr(main.client.interactions, "create", _rate_limited_once(calls))
    monkeypatch.setattr(run.time, "sleep", waits.append)
    run.run(run_args(tmp_path, tests=["control_short"], repeats=1, delay=run.MAX_WAIT, backoff=run.MAX_WAIT))
    assert waits == [run.MAX_WAIT, run.MAX_WAIT]  # before the retry, then after the call
    assert run.MAX_WAIT == kb_benchmark.MAX_WAIT  # a copy, so the two benchmarks take the same waits


@pytest.mark.parametrize("backoff, retries, waits", [
    (10.0, 4, [10.0, 20.0, 40.0, 80.0]),  # each wait twice the one before
    (30_000.0, 4, [30_000.0, 60_000.0, 24 * 60 * 60, 24 * 60 * 60]),  # but no longer than a day
    (0.0, 1100, [0.0] * 1100),  # 0.0 * 2**1024 raised OverflowError, so a run with no backoff crashed
])
def test_the_wait_before_a_retry_doubles_up_to_the_longest_allowed(monkeypatch, backoff, retries, waits):
    stored = {"status": db.STATUS_UPSTREAM_ERROR, "http_status": 429, "input_tokens_reported": None,
              "output_tokens": None, "total_tokens": None}
    response = SimpleNamespace(status_code=429, json=lambda: {"detail": {"request_id": "r1"}})
    client = SimpleNamespace(post=lambda path, json: response)
    requests = SimpleNamespace(fetch_requests=lambda request_id: [stored])
    slept = []
    monkeypatch.setattr(run.time, "sleep", slept.append)
    row = run._call(client, requests, cases.TESTS["control_short"], "none",
                    SimpleNamespace(retries=retries, backoff=backoff))
    assert (row["attempts"], row["http_status"]) == (retries + 1, 429)
    assert slept == waits
