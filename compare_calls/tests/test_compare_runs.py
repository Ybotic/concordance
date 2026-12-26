"""Tests for compare_runs.py. Run from the repo root:

    python -m unittest discover -s compare_calls/tests
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import compare_runs as cr  # noqa: E402

EXAMPLES = HERE.parent / "examples"


def call(seq: int, stage: str, user: str, answer: str, system: str = "Extract rules.") -> dict:
    return {
        "sequence": seq,
        "stage": stage,
        "request": {
            "model": "toy-model",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 1.0,
        },
        "response": {"content": answer, "finish_reason": "stop"},
    }


class RunBuilder:
    """Writes run directories into a temporary root."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write(self, run_id: str, calls: list[dict], stages: dict[str, object] | None = None) -> str:
        run_dir = self.root / run_id
        run_dir.mkdir(parents=True)
        with (run_dir / "calls.jsonl").open("w", encoding="utf-8") as handle:
            for item in calls:
                handle.write(json.dumps({"run_id": run_id, **item}) + "\n")
        if stages:
            (run_dir / "stages").mkdir()
            for name, artifact in stages.items():
                (run_dir / "stages" / f"{name}.json").write_text(json.dumps(artifact), encoding="utf-8")
        return str(run_dir)

    def write_raw(self, run_id: str, text: str) -> str:
        run_dir = self.root / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "calls.jsonl").write_text(text, encoding="utf-8")
        return str(run_dir)


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.runs = RunBuilder(Path(self._tmp.name))

    def tearDown(self) -> None:
        self._tmp.cleanup()


class IdenticalRequestGrouping(TempCase):
    def test_same_request_in_every_run_is_one_repeated_hash(self) -> None:
        dirs = [
            self.runs.write(r, [call(1, "interpret", "Lights off at 18:00.", '["lights off"]')])
            for r in ("run_1", "run_2", "run_3")
        ]
        rep = cr.analyze(dirs)["repeated_requests"]
        self.assertEqual(rep["distinct_requests"], 1)
        self.assertEqual(rep["repeated_across_runs"], 1)
        self.assertEqual(rep["repeated_in_all_runs"], 1)
        self.assertEqual(rep["repeated_with_changed_output"], 0)
        self.assertEqual(rep["seen_in_one_run_only"], 0)

    def test_key_order_and_extra_record_keys_do_not_change_identity(self) -> None:
        a = call(1, "s", "x", "y")
        b = call(1, "s", "x", "y")
        b["request"] = dict(reversed(list(b["request"].items())))
        b["captured_at"] = "ignored"
        dirs = [self.runs.write("run_1", [a]), self.runs.write("run_2", [b])]
        self.assertEqual(cr.analyze(dirs)["repeated_requests"]["repeated_across_runs"], 1)

    def test_request_in_two_of_three_runs(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "s", "shared", "a")]),
            self.runs.write("run_2", [call(1, "s", "shared", "a")]),
            self.runs.write("run_3", [call(1, "s", "other", "a")]),
        ]
        rep = cr.analyze(dirs)["repeated_requests"]
        self.assertEqual(rep["repeated_across_runs"], 1)
        self.assertEqual(rep["repeated_in_all_runs"], 0)
        self.assertEqual(rep["seen_in_one_run_only"], 1)


class ChangedOutput(TempCase):
    def test_same_request_different_response_is_reported(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "s", "same", "answer A")]),
            self.runs.write("run_2", [call(1, "s", "same", "answer B")]),
            self.runs.write("run_3", [call(1, "s", "same", "answer A")]),
        ]
        rep = cr.analyze(dirs)["repeated_requests"]
        self.assertEqual(rep["repeated_with_changed_output"], 1)
        changed = rep["changed"][0]
        self.assertEqual(changed["distinct_responses"], 2)
        self.assertEqual([o["call_id"] for o in changed["occurrences"]], ["run_1-1", "run_2-1", "run_3-1"])


class NearIdentical(TempCase):
    def _pair(self, user_a: str, user_b: str) -> list[dict]:
        dirs = [
            self.runs.write("run_1", [call(1, "interpret", user_a, "r")]),
            self.runs.write("run_2", [call(1, "interpret", user_b, "r")]),
        ]
        return cr.analyze(dirs, max_diff_lines=50)["near_identical"]

    def test_one_line_changed(self) -> None:
        body = "\n".join(f"Rule line {i}." for i in range(30))
        near = self._pair(f"Section id: aaaa\n{body}", f"Section id: bbbb\n{body}")
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0]["differing_lines"], 1)
        self.assertEqual(near[0]["matched_by"], "position")
        self.assertTrue(near[0]["response_identical"])
        changes = [l for l in near[0]["diff"] if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        self.assertEqual(changes, ["-Section id: aaaa", "+Section id: bbbb"])

    def test_two_lines_changed_and_one_removed(self) -> None:
        lines = [f"Line {i}." for i in range(20)]
        other = list(lines)
        other[3] = "Line 3 changed."
        other[12] = "Line 12 changed."
        del other[18]
        near = self._pair("\n".join(lines), "\n".join(other))
        self.assertEqual(near[0]["differing_lines"], 3)

    def test_diff_is_truncated_at_max_lines(self) -> None:
        a = "\n".join(f"id-{i} a" for i in range(10)) + "\n" + "\n".join(f"same {i}" for i in range(40))
        b = "\n".join(f"id-{i} b" for i in range(10)) + "\n" + "\n".join(f"same {i}" for i in range(40))
        dirs = [
            self.runs.write("run_1", [call(1, "s", a, "r")]),
            self.runs.write("run_2", [call(1, "s", b, "r")]),
        ]
        near = cr.analyze(dirs, max_diff_lines=4)["near_identical"][0]
        changes = [l for l in near["diff"] if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        self.assertEqual(len(changes), 4)
        self.assertTrue(near["diff_truncated"])
        self.assertEqual(near["differing_lines"], 10)

    def test_reordered_calls_pair_by_similarity(self) -> None:
        texts = [
            "\n".join([f"Section id: {sid}", f"Title: {title}", *[f"{title} rule {i}" for i in range(8)]])
            for sid, title in (("x1", "Kitchen"), ("x2", "Parking"))
        ]
        moved = [t.replace("x1", "y1").replace("x2", "y2") for t in texts]
        dirs = [
            self.runs.write("run_1", [call(1, "s", texts[0], "a"), call(2, "s", texts[1], "b")]),
            self.runs.write("run_2", [call(1, "s", moved[1], "b"), call(2, "s", moved[0], "a")]),
        ]
        near = cr.analyze(dirs)["near_identical"]
        pairs = {(n["baseline_call_id"], n["call_id"]): n for n in near}
        self.assertEqual(set(pairs), {("run_1-1", "run_2-2"), ("run_1-2", "run_2-1")})
        for item in near:
            self.assertEqual(item["matched_by"], "similarity")
            self.assertEqual(item["differing_lines"], 1)

    def test_reordered_calls_with_shared_template_are_not_mispaired(self) -> None:
        template = [f"Instruction line {i}." for i in range(20)]

        def prompt(sid: str, topic: str) -> str:
            return "\n".join([*template, f"Section id: {sid}", *[f"{topic} rule {i}" for i in range(4)]])

        dirs = [
            self.runs.write("run_1", [call(1, "s", prompt("x1", "Kitchen"), "a"), call(2, "s", prompt("x2", "Parking"), "b")]),
            self.runs.write("run_2", [call(1, "s", prompt("y2", "Parking"), "b"), call(2, "s", prompt("y1", "Kitchen"), "a")]),
        ]
        near = cr.analyze(dirs)["near_identical"]
        self.assertEqual(
            {(n["baseline_call_id"], n["call_id"]) for n in near}, {("run_1-1", "run_2-2"), ("run_1-2", "run_2-1")}
        )
        self.assertTrue(all(n["differing_lines"] == 1 for n in near))

    def test_identical_requests_are_not_near_identical(self) -> None:
        dirs = [self.runs.write(r, [call(1, "s", "same", "r")]) for r in ("run_1", "run_2")]
        result = cr.analyze(dirs)
        self.assertEqual(result["near_identical"], [])
        self.assertEqual(result["unpaired"], [])

    def test_unrelated_requests_are_unpaired(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "s", "\n".join(f"alpha {i}" for i in range(12)), "r")]),
            self.runs.write("run_2", [call(1, "s", "\n".join(f"omega {i}" for i in range(12)), "r")]),
        ]
        result = cr.analyze(dirs)
        self.assertEqual(result["near_identical"], [])
        self.assertEqual(result["unpaired"][0]["baseline_only"], ["run_1-1"])
        self.assertEqual(result["unpaired"][0]["run_only"], ["run_2-1"])


class FirstDivergentStage(TempCase):
    def _calls(self) -> list[dict]:
        # Stage names are chosen so alphabetical order differs from pipeline order.
        return [call(1, "zeta", "z", "z"), call(2, "beta", "b", "b"), call(3, "alpha", "a", "a")]

    def test_first_divergent_follows_call_sequence(self) -> None:
        same = {"zeta": {"v": 1}, "beta": {"v": 1}, "alpha": {"v": 1}}
        differ = {"zeta": {"v": 1}, "beta": {"v": 2}, "alpha": {"v": 2}}
        dirs = [
            self.runs.write("run_1", self._calls(), same),
            self.runs.write("run_2", self._calls(), same),
            self.runs.write("run_3", self._calls(), differ),
        ]
        stages = cr.analyze(dirs)["stages"]
        self.assertEqual(stages["order"], ["zeta", "beta", "alpha"])
        self.assertEqual(stages["first_divergent"], "beta")
        self.assertEqual(stages["diff"]["run_a"], "run_1")
        self.assertEqual(stages["diff"]["run_b"], "run_3")
        self.assertIn('-  "v": 1', stages["diff"]["lines"])
        self.assertIn('+  "v": 2', stages["diff"]["lines"])

    def test_no_divergence(self) -> None:
        same = {"zeta": [1], "beta": [2], "alpha": [3]}
        dirs = [self.runs.write(r, self._calls(), same) for r in ("run_1", "run_2")]
        stages = cr.analyze(dirs)["stages"]
        self.assertIsNone(stages["first_divergent"])
        self.assertIsNone(stages["diff"])

    def test_missing_artifact_counts_as_divergence(self) -> None:
        dirs = [
            self.runs.write("run_1", self._calls(), {"zeta": 1, "beta": 1}),
            self.runs.write("run_2", self._calls(), {"zeta": 1}),
        ]
        stages = cr.analyze(dirs)["stages"]
        self.assertEqual(stages["first_divergent"], "beta")
        self.assertIsNone(stages["hashes"]["beta"]["run_2"])

    def test_stage_order_override(self) -> None:
        dirs = [
            self.runs.write("run_1", self._calls(), {"zeta": 1, "beta": 1, "alpha": 1}),
            self.runs.write("run_2", self._calls(), {"zeta": 2, "beta": 1, "alpha": 2}),
        ]
        stages = cr.analyze(dirs, stage_order_override=["alpha"])["stages"]
        self.assertEqual(stages["order"], ["alpha", "zeta", "beta"])
        self.assertEqual(stages["first_divergent"], "alpha")


class NormalizeRegex(TempCase):
    def _dirs(self) -> list[str]:
        return [
            self.runs.write(
                "run_1",
                [call(1, "s", "Section id: 3f9a2c71d0be4e58\nText.", "rule for 3f9a2c71d0be4e58")],
                {"commit": {"3f9a2c71d0be4e58": ["rule"]}},
            ),
            self.runs.write(
                "run_2",
                [call(1, "s", "Section id: c04b7e19a8f25d36\nText.", "rule for c04b7e19a8f25d36")],
                {"commit": {"c04b7e19a8f25d36": ["rule"]}},
            ),
        ]

    def test_without_normalisation_ids_differ(self) -> None:
        result = cr.analyze(self._dirs(), final="commit")
        self.assertEqual(result["repeated_requests"]["repeated_across_runs"], 0)
        self.assertEqual(len(result["near_identical"]), 1)
        self.assertFalse(result["final"]["all_agree"])
        self.assertIsNone(result["repeated_requests"]["without_normalization"])

    def test_masked_ids_make_requests_responses_and_artifacts_identical(self) -> None:
        result = cr.analyze(self._dirs(), final="commit", normalize=[r"[0-9a-f]{16}"])
        rep = result["repeated_requests"]
        self.assertEqual(rep["repeated_across_runs"], 1)
        self.assertEqual(rep["repeated_with_changed_output"], 0)
        self.assertEqual(rep["without_normalization"]["repeated_across_runs"], 0)
        self.assertEqual(result["near_identical"], [])
        self.assertTrue(result["final"]["all_agree"])

    def test_colliding_normalised_keys_are_kept(self) -> None:
        normalizer = cr.Normalizer([r"\d+"])
        self.assertEqual(normalizer.value({"a1": 1, "a2": 2}), {"a<normalized>": 1, "a<normalized>#2": 2})

    def test_invalid_pattern_is_an_input_error(self) -> None:
        with self.assertRaises(cr.InputError) as ctx:
            cr.analyze(self._dirs(), normalize=["("])
        self.assertIn("--normalize-regex", str(ctx.exception))


class FinalStage(TempCase):
    def test_all_runs_agree(self) -> None:
        dirs = [self.runs.write(r, [call(1, "commit", "c", "c")], {"commit": {"rules": [1, 2]}}) for r in ("run_1", "run_2")]
        final = cr.analyze(dirs, final="commit")["final"]
        self.assertTrue(final["all_agree"])
        self.assertEqual(final["distinct"], 1)

    def test_runs_disagree(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "commit", "c", "c")], {"commit": {"rules": [1, 2]}}),
            self.runs.write("run_2", [call(1, "commit", "c", "c")], {"commit": {"rules": [1]}}),
            self.runs.write("run_3", [call(1, "commit", "c", "c")], {"commit": {"rules": [1, 2]}}),
        ]
        final = cr.analyze(dirs, final="commit")["final"]
        self.assertFalse(final["all_agree"])
        self.assertEqual(final["distinct"], 2)
        self.assertEqual(final["hashes"]["run_1"], final["hashes"]["run_3"])

    def test_artifact_key_order_does_not_matter(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "s", "c", "c")], {"commit": {"a": 1, "b": 2}}),
            self.runs.write("run_2", [call(1, "s", "c", "c")], {"commit": {"b": 2, "a": 1}}),
        ]
        self.assertTrue(cr.analyze(dirs, final="commit")["final"]["all_agree"])

    def test_missing_in_one_run_is_disagreement(self) -> None:
        dirs = [
            self.runs.write("run_1", [call(1, "s", "c", "c")], {"commit": {}}),
            self.runs.write("run_2", [call(1, "s", "c", "c")], {"other": {}}),
        ]
        final = cr.analyze(dirs, final="commit")["final"]
        self.assertFalse(final["all_agree"])

    def test_unknown_final_stage_is_an_error(self) -> None:
        dirs = [self.runs.write(r, [call(1, "s", "c", "c")], {"commit": {}}) for r in ("run_1", "run_2")]
        with self.assertRaises(cr.InputError) as ctx:
            cr.analyze(dirs, final="comit")
        self.assertIn("stages found: commit", str(ctx.exception))

    def test_not_requested(self) -> None:
        dirs = [self.runs.write(r, [call(1, "s", "c", "c")]) for r in ("run_1", "run_2")]
        self.assertIsNone(cr.analyze(dirs)["final"])


class MalformedInput(TempCase):
    def _error(self, text: str) -> str:
        bad = self.runs.write_raw("run_1", text)
        good = self.runs.write("run_2", [call(1, "s", "c", "c")])
        with self.assertRaises(cr.InputError) as ctx:
            cr.analyze([bad, good])
        return str(ctx.exception)

    def test_missing_key_names_line_and_key(self) -> None:
        ok = json.dumps({"run_id": "run_1", **call(1, "s", "c", "c")})
        broken = {"run_id": "run_1", **call(2, "s", "c", "c")}
        del broken["stage"]
        message = self._error(ok + "\n" + json.dumps(broken) + "\n")
        self.assertIn("calls.jsonl:2:", message)
        self.assertIn("'stage'", message)

    def test_invalid_json_names_line(self) -> None:
        message = self._error('{"run_id": "run_1",\n')
        self.assertIn("calls.jsonl:1: invalid JSON", message)

    def test_wrong_type(self) -> None:
        record = {"run_id": "run_1", **call(1, "s", "c", "c")}
        record["sequence"] = "1"
        self.assertIn("key 'sequence' must be an integer", self._error(json.dumps(record)))

    def test_missing_response_content(self) -> None:
        record = {"run_id": "run_1", **call(1, "s", "c", "c")}
        record["response"] = {"finish_reason": "stop"}
        self.assertIn("'response.content'", self._error(json.dumps(record)))

    def test_null_content_without_tool_calls(self) -> None:
        for extra in ({}, {"tool_calls": None}, {"tool_calls": []}):
            with self.subTest(extra=extra):
                self.runs.root = Path(self._tmp.name) / repr(extra)
                record = {"run_id": "run_1", **call(1, "s", "c", "c")}
                record["response"] = {"content": None, **extra}
                self.assertIn("key 'response.content' must be a string, got null", self._error(json.dumps(record)))

    def test_malformed_tool_calls(self) -> None:
        good = {"function": {"name": "f", "arguments": "{}"}}
        cases = [
            ({"a": 1}, "key 'response.tool_calls' must be a list, got dict"),
            ([good, "f"], "key 'response.tool_calls[1]' must be a JSON object, got str"),
            ([{"id": "x"}], "missing required key 'response.tool_calls[0].function'"),
            ([{"function": None}], "key 'response.tool_calls[0].function' must be a JSON object, got null"),
            ([{"function": {"arguments": "{}"}}], "missing required key 'response.tool_calls[0].function.name'"),
            (
                [{"function": {"name": "", "arguments": "{}"}}],
                "key 'response.tool_calls[0].function.name' must be a non-empty string, got str",
            ),
            ([{"function": {"name": "f"}}], "missing required key 'response.tool_calls[0].function.arguments'"),
            (
                [{"function": {"name": "f", "arguments": {}}}],
                "key 'response.tool_calls[0].function.arguments' must be a string, got dict",
            ),
        ]
        for index, (tool_calls, expected) in enumerate(cases):
            with self.subTest(expected=expected):
                self.runs.root = Path(self._tmp.name) / str(index)
                record = {"run_id": "run_1", **call(1, "s", "c", "c")}
                record["response"]["tool_calls"] = tool_calls
                message = self._error(json.dumps(record))
                self.assertIn("calls.jsonl:1: ", message)
                self.assertIn(expected, message)

    def test_duplicate_sequence(self) -> None:
        line = json.dumps({"run_id": "run_1", **call(1, "s", "c", "c")})
        self.assertIn("already used on line 1", self._error(line + "\n" + line + "\n"))

    def test_duplicate_run_ids_across_directories(self) -> None:
        a = self.runs.write("run_1", [call(1, "s", "c", "c")])
        b_dir = self.runs.root / "copy"
        b_dir.mkdir()
        (b_dir / "calls.jsonl").write_text(Path(a, "calls.jsonl").read_text())
        with self.assertRaises(cr.InputError) as ctx:
            cr.analyze([a, str(b_dir)])
        self.assertIn("distinct run_id", str(ctx.exception))

    def test_cli_reports_error_and_exit_code(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = cr.main([str(self.runs.root / "nope"), str(self.runs.root / "nope2")])
        self.assertEqual(code, 2)
        self.assertIn("error:", stderr.getvalue())

    def test_call_id_default(self) -> None:
        dirs = [self.runs.write(r, [call(7, "s", "c", "c")]) for r in ("run_1", "run_2")]
        rep = cr.analyze(dirs)
        self.assertEqual(rep["repeated_requests"]["repeated_across_runs"], 1)
        dirs2 = [self.runs.write(r, [call(7, "s", f"c {r}", "c")]) for r in ("run_a", "run_b")]
        near = cr.analyze(dirs2)["near_identical"]
        self.assertEqual(near[0]["baseline_call_id"], "run_a-7")


class ToolCalls(TempCase):
    def _call(self, content: object, *tools: tuple[str, str], call_id: str = "call_1") -> dict:
        item = call(1, "decide", "Decide loan application 1.", "")
        item["response"] = {
            "content": content,
            "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": f"{call_id}_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
                for i, (name, arguments) in enumerate(tools)
            ],
        }
        return item

    def _compare(self, a: dict, b: dict, **kwargs: object) -> dict:
        return cr.analyze([self.runs.write("run_1", [a]), self.runs.write("run_2", [b])], **kwargs)

    def _changed(self, a: dict, b: dict, **kwargs: object) -> int:
        return self._compare(a, b, **kwargs)["repeated_requests"]["repeated_with_changed_output"]

    def test_different_arguments_are_reported_with_the_call_that_changed(self) -> None:
        for content in ("", None):
            with self.subTest(content=content):
                self.runs.root = Path(self._tmp.name) / repr(content)
                result = self._compare(
                    self._call(content, ("decide_loan", '{"decision": "approve"}')),
                    self._call(content, ("decide_loan", '{"decision": "deny"}')),
                )
                self.assertEqual(result["repeated_requests"]["repeated_with_changed_output"], 1)
                report = cr.render_markdown(result)
                self.assertIn('-decide_loan({"decision":"approve"})', report)
                self.assertIn('+decide_loan({"decision":"deny"})', report)

    def test_different_tool_name_is_reported(self) -> None:
        self.assertEqual(self._changed(self._call("", ("approve", "{}")), self._call("", ("deny", "{}"))), 1)

    def test_different_text_with_same_tool_calls_is_reported(self) -> None:
        result = self._compare(self._call("a", ("f", "{}")), self._call("b", ("f", "{}")))
        self.assertEqual(result["repeated_requests"]["repeated_with_changed_output"], 1)
        self.assertEqual(result["repeated_requests"]["changed"][0]["tool_call_diffs"], [])

    def test_tool_call_against_text_reply_is_reported(self) -> None:
        a = call(1, "decide", "Decide loan application 1.", "")
        self.assertEqual(self._changed(a, self._call("", ("f", "{}"))), 1)

    def test_id_alone_does_not_matter(self) -> None:
        tool = ("decide_loan", '{"decision": "approve"}')
        self.assertEqual(self._changed(self._call("", tool, call_id="x"), self._call("", tool, call_id="y")), 0)

    def test_null_and_empty_content_are_the_same_text(self) -> None:
        self.assertEqual(self._changed(self._call(None, ("f", "{}")), self._call("", ("f", "{}"))), 0)

    def test_argument_key_order_and_spacing_do_not_matter(self) -> None:
        a = self._call(None, ("f", '{"a": 1, "b": {"c": 2, "d": 3}}'))
        b = self._call(None, ("f", '{"b":{"d":3,"c":2},"a":1}'))
        self.assertEqual(self._changed(a, b), 0)

    def test_invalid_json_arguments_compare_as_raw_text(self) -> None:
        cut_off = '{"decision": "app'
        cases = [(cut_off, cut_off, 0), (cut_off, '{"decision":"app', 1), ("approve", '"approve"', 1)]
        for index, (a, b, expected) in enumerate(cases):
            with self.subTest(a=a, b=b):
                self.runs.root = Path(self._tmp.name) / str(index)
                self.assertEqual(self._changed(self._call(None, ("f", a)), self._call(None, ("f", b))), expected)

    def test_arguments_with_a_lone_surrogate_compare_as_raw_text(self) -> None:
        a, b = self._call(None, ("f", '{"a": "\\ud83d"}')), self._call(None, ("f", '{"a": "\\ud83e"}'))
        self.assertEqual(self._changed(a, b), 1)

    def test_only_the_changed_call_of_two_is_shown(self) -> None:
        result = self._compare(
            self._call(None, ("lookup", '{"id": 1}'), ("decide", '{"ok": true}')),
            self._call(None, ("lookup", '{"id": 1}'), ("decide", '{"ok": false}')),
        )
        diff = result["repeated_requests"]["changed"][0]["tool_call_diffs"][0]
        self.assertEqual((diff["baseline_call_id"], diff["call_id"]), ("run_1-1", "run_2-1"))
        self.assertEqual(diff["lines"][2:], ["@@ -2 +2 @@", '-decide({"ok":true})', '+decide({"ok":false})'])

    def test_order_of_tool_calls_matters(self) -> None:
        a, b = ("lookup", "{}"), ("decide", "{}")
        self.assertEqual(self._changed(self._call(None, a, b), self._call(None, b, a)), 1)

    def test_each_distinct_set_of_tool_calls_is_shown_once(self) -> None:
        dirs = [
            self.runs.write(f"run_{i}", [self._call(None, ("f", arguments))])
            for i, arguments in enumerate(("1", "2", "2", "1", "3"), start=1)
        ]
        diffs = cr.analyze(dirs)["repeated_requests"]["changed"][0]["tool_call_diffs"]
        self.assertEqual([d["call_id"] for d in diffs], ["run_2-1", "run_5-1"])

    def test_normalisation_covers_names_and_arguments(self) -> None:
        a = self._call(None, ("decide_a1", '{"key_a1": "ref a1"}'), ("f", "cut off a1"))
        b = self._call(None, ("decide_b2", '{"key_b2": "ref b2"}'), ("f", "cut off b2"))
        dirs = [self.runs.write("run_1", [a]), self.runs.write("run_2", [b])]
        self.assertEqual(cr.analyze(dirs)["repeated_requests"]["repeated_with_changed_output"], 1)
        rep = cr.analyze(dirs, normalize=[r"[ab]\d"])["repeated_requests"]
        self.assertEqual(rep["repeated_with_changed_output"], 0)
        self.assertEqual(rep["without_normalization"]["repeated_with_changed_output"], 1)

    def test_text_only_hash_is_unchanged(self) -> None:
        for extra in ({}, {"tool_calls": None}, {"tool_calls": []}):
            with self.subTest(extra=extra):
                record = {"run_id": "run_1", **call(1, "s", "c", "answer A")}
                record["response"].update(extra)
                self.runs.root = Path(self._tmp.name) / repr(extra)
                run = cr.load_run(Path(self.runs.write_raw("run_1", json.dumps(record))), cr.Normalizer([]))
                # SHA-256 of the UTF-8 bytes of "answer A", written out so the identity cannot drift.
                expected = "63992b1ee060a416f2830d955e143153382fc4e6672b983758b37ac23d71a14c"
                self.assertEqual(run.calls[0].response_hash, expected)
                self.assertEqual(run.calls[0].raw_response_hash, expected)


class Examples(unittest.TestCase):
    def _runs(self, name: str) -> list[str]:
        return [str(EXAMPLES / name / f"run_{i}") for i in (1, 2, 3)]

    def test_random_ids(self) -> None:
        result = cr.analyze(self._runs("random_ids"), final="commit")
        self.assertEqual(result["stages"]["first_divergent"], "interpret")
        self.assertFalse(result["final"]["all_agree"])
        interpret = [n for n in result["near_identical"] if n["stage"] == "interpret"]
        self.assertEqual(len(interpret), 6)
        self.assertTrue(all(n["differing_lines"] == 1 for n in interpret))

    def test_aliased_ids(self) -> None:
        result = cr.analyze(self._runs("aliased_ids"), final="commit")
        self.assertEqual(result["near_identical"], [])
        self.assertIsNone(result["stages"]["first_divergent"])
        self.assertTrue(result["final"]["all_agree"])
        rep = result["repeated_requests"]
        self.assertEqual(rep["repeated_in_all_runs"], rep["distinct_requests"])
        self.assertEqual(rep["repeated_with_changed_output"], 0)

    def test_tool_calls(self) -> None:
        result = cr.analyze(self._runs("tool_calls"))
        changed = result["repeated_requests"]["changed"]
        self.assertEqual(len(changed), 1)
        hashes = [o["response_hash"] for o in changed[0]["occurrences"]]
        self.assertEqual(hashes[0], hashes[2])
        self.assertNotEqual(hashes[0], hashes[1])
        report = (EXAMPLES / "tool_calls" / "REPORT.md").read_text(encoding="utf-8")
        self.assertEqual(cr.render_markdown(result), report)

    def test_output_is_deterministic_and_independent_of_argument_order(self) -> None:
        runs = self._runs("random_ids")
        first = cr.render_markdown(cr.analyze(runs, final="commit"))
        second = cr.render_markdown(cr.analyze(list(reversed(runs)), final="commit"))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
