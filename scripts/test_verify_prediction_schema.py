"""Focused tests for the offline T/P/Q admission verifier."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from verify_prediction_schema import AdmissionError, prediction_inputs


def event(second, sequence):
    return {"at": f"2026-12-03T00:00:{second:02d}Z", "event_sequence": sequence}


def schedule_digest(schedule):
    return hashlib.sha256(
        json.dumps(schedule, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sequential_fixture():
    old = fixture()
    identity = {field: old["query"][field] for field in ("reader_id", "session_id")}
    contexts = ("Early winds gather.", "The next reading opens.", "Hidden future static text.")
    spans = ((0, 5), (4, 8), (0, 6))
    blocks, texts, gazes = [], [], []
    for index, (context, (start, end)) in enumerate(zip(contexts, spans), 1):
        base = (index - 1) * 10
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
        target = {
            "item_id": f"item-{index}", "form_group": f"form-{index}",
            "article_group": f"article-{index}", "sense_family": f"sense-{index}",
            "target_start": start, "target_end": end,
            "revealed": event(base + 5, base + 6),
            "answer_locked": event(base + 8, base + 8),
        }
        blocks.append({
            "block_index": index, "context_sha256": digest, "layout_id": f"layout-{index}",
            "opened": event(base + 1, base + 1), "completed": event(base + 4, base + 3),
            "freeze": event(base + 5, base + 5),
            "targets": [target],
        })
        texts.append({
            **identity, "block_index": index, "context_sha256": digest, "context": context,
            "available_at": event(base + 1, base + 1)["at"], "event_sequence": base + 1,
        })
        gazes.append({
            **old["gaze"], **identity, "capture_id": f"capture-{index}", "block_index": index,
            "context_sha256": digest, "layout_id": f"layout-{index}", "item_id": target["item_id"],
            "target_start": start, "target_end": end,
            "observed_started_at": event(base + 2, 0)["at"],
            "observed_ended_at": event(base + 3, 0)["at"],
            "available_at": event(base + 5, 0)["at"], "event_sequence": base + 4,
        })
    query = {
        **identity, "block_index": 2, "context_sha256": blocks[1]["context_sha256"],
        **{key: blocks[1]["targets"][0][key] for key in ("item_id", "form_group", "article_group", "sense_family")},
    }
    history = old["history"]
    history[0]["available_at"] = "2026-12-02T00:00:03Z"
    history[0]["event_sequence"] = 0
    return {
        "schema_version": "lexigaze-tpq-admission-sequential-v2", "query": query,
        "schedule": {**identity, "provenance": "controlled_verified",
                     "gaze_gate_version": "synthetic-gate-v1", "blocks": blocks},
        "texts": texts, "history": history, "gazes": gazes,
    }


def check_sequential(manifest):
    return prediction_inputs(manifest, schedule_sha256=schedule_digest(manifest["schedule"]))


def fixture():
    text = "Clouds gathered behind the hill."
    query = {
        "reader_id": "synthetic-reader",
        "session_id": "synthetic-session",
        "item_id": "synthetic-query",
        "form_group": "query-form",
        "article_group": "query-article",
        "sense_family": "query-sense",
        "context_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "block_index": 1,
    }
    return {
        "schema_version": "lexigaze-tpq-admission-draft-v1",
        "query": query,
        "boundary": {
            "first_question_cutoff_at": "2026-12-03T00:00:10Z",
            "snapshot_sequence": 10,
            "first_question_release_sequence": 11,
            "gaze_gate_version": "synthetic-gate-v1",
        },
        "text": {
            "context": text,
            "target_start": 0,
            "target_end": 6,
            "available_at": "2026-12-03T00:00:00Z",
            "event_sequence": 1,
        },
        "reading_window": {
            "layout_id": "synthetic-layout",
            "started_at": "2026-12-03T00:00:04Z",
            "ended_at": "2026-12-03T00:00:09Z",
        },
        "history": [
            {
                **query,
                "session_id": "prior-session",
                "item_id": "independent-item",
                "form_group": "independent-form",
                "article_group": "independent-article",
                "sense_family": "independent-sense",
                "context_sha256": hashlib.sha256(b"Independent passage").hexdigest(),
                "record_id": "prior-anchor",
                "source": "independent_anchor",
                "provenance": "controlled_verified",
                "authorized": True,
                "answer_locked_at": "2026-12-02T00:00:02Z",
                "available_at": "2026-12-03T00:00:02Z",
                "event_sequence": 2,
                "answered": 1,
                "correct": 1,
            }
        ],
        "gaze": {
            "session_id": query["session_id"],
            "item_id": query["item_id"],
            "block_index": query["block_index"],
            "context_sha256": query["context_sha256"],
            "target_start": 0,
            "target_end": 6,
            "layout_id": "synthetic-layout",
            "capture_id": "synthetic-capture",
            "observed_started_at": "2026-12-03T00:00:05Z",
            "observed_ended_at": "2026-12-03T00:00:08Z",
            "available_at": "2026-12-03T00:00:09Z",
            "event_sequence": 9,
            "provenance": "controlled_verified",
            "authorized": True,
            "clock_binding": "verified",
            "layout_binding": "verified",
            "gate_version": "synthetic-gate-v1",
            "gate_basis": "independent_sensing_error",
            "gate_status": "pass",
            "values": {"dwell_ms": 125.0, "fixation_count": 1},
        },
    }


class PredictionAdmissionTests(unittest.TestCase):
    def test_qualified_data_projects_only_arm_fields(self):
        manifest = fixture()
        result = prediction_inputs(manifest)
        self.assertEqual(result["effective_arms"], {"T": "T", "P": "P", "Q": "Q"})
        t, p, q = (result["model_inputs"][arm] for arm in ("T", "P", "Q"))
        self.assertEqual(set(t), {"context", "target_start", "target_end"})
        self.assertEqual(p["history"], {"independent_anchor": {"correct": 1, "answered": 1}})
        self.assertEqual(q.pop("gaze"), manifest["gaze"]["values"])
        self.assertEqual(q, p)

    def test_missing_or_unqualified_gaze_returns_the_same_p_input(self):
        cases = {
            "NOT_COLLECTED": ("gaze", None),
            "READING_WINDOW_UNKNOWN": ("reading_window", None),
            "GAZE_TIMING_UNKNOWN": ("available_at", None),
            "QUALITY_FAIL": ("gate_status", "fail"),
            "QUALITY_UNKNOWN": ("gate_status", "unknown"),
            "QUALITY_GATE_NOT_INDEPENDENT": ("gate_basis", "query_correctness"),
            "GAZE_PROVENANCE_UNKNOWN": ("provenance", "unknown"),
            "CLOCK_BINDING_UNKNOWN": ("clock_binding", "unknown"),
            "GAZE_BINDING_MISMATCH": ("block_index", 2),
            "OUTSIDE_READING_WINDOW": ("observed_started_at", "2026-12-03T00:00:03Z"),
            "GAZE_BINDING_MISMATCH:layout": ("layout_id", "other-layout"),
            "QUALITY_GATE_VERSION_MISMATCH": ("gate_version", "unexpected-gate"),
            "AFTER_GLOBAL_CUTOFF": ("observed_ended_at", "2026-12-03T00:00:11Z"),
            "AFTER_GLOBAL_CUTOFF:late arrival": ("available_at", "2026-12-03T00:00:11Z"),
            "AFTER_GLOBAL_CUTOFF:event order": ("event_sequence", 11),
        }
        for name, (field, value) in cases.items():
            with self.subTest(name=name):
                manifest = fixture()
                if field in {"gaze", "reading_window"}:
                    manifest[field] = value
                else:
                    manifest["gaze"][field] = value
                result = prediction_inputs(manifest)
                self.assertEqual(result["gaze_reason"], name.split(":")[0])
                self.assertEqual(result["effective_arms"]["Q"], "P")
                self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])

    def test_unknown_or_leaking_history_returns_the_same_t_input(self):
        cases = {
            "NO_PERSONAL_SUPPORT": ("history", []),
            "HISTORY_PROVENANCE_UNKNOWN": ("provenance", "unknown"),
            "UNAUTHORIZED_HISTORY": ("authorized", False),
            "POST_CUTOFF_HISTORY": ("answer_locked_at", "2026-12-03T00:00:12Z"),
            "HISTORY_TIMING_UNKNOWN": ("available_at", None),
            "POST_CUTOFF_HISTORY:late arrival": ("available_at", "2026-12-03T00:00:12Z"),
            "SAME_SESSION_HISTORY": ("session_id", "synthetic-session"),
            "READER_MISMATCH": ("reader_id", "other-reader"),
            "SUPPORT_QUERY_FAMILY_OVERLAP": ("sense_family", "query-sense"),
            "SUPPORT_QUERY_FAMILY_OVERLAP:content": ("article_group", "query-article"),
            "SUPPORT_QUERY_FAMILY_OVERLAP:form": ("form_group", "query-form"),
        }
        for name, (field, value) in cases.items():
            with self.subTest(name=name):
                manifest = fixture()
                if field == "history":
                    manifest[field] = value
                else:
                    manifest["history"][0][field] = value
                result = prediction_inputs(manifest)
                self.assertIn(name.split(":")[0], result["history_reasons"])
                self.assertEqual(result["gaze_reason"], "Q_COLD_START_UNVALIDATED")
                self.assertEqual(result["effective_arms"], {"T": "T", "P": "T", "Q": "T"})
                self.assertIs(result["model_inputs"]["P"], result["model_inputs"]["T"])
                self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])

    def test_leakage_fields_are_rejected_even_in_unqualified_groups(self):
        for group, field in (
            ("text", "options"),
            ("text", "gold"),
            ("text", "correct_option_id"),
            ("text", "prompt"),
            ("history", "confidence"),
            ("gaze", "review_requested"),
            ("query", "correctness"),
        ):
            with self.subTest(group=group, field=field):
                manifest = fixture()
                location = manifest[group][0] if group == "history" else manifest[group]
                location[field] = "synthetic leak"
                manifest["gaze"]["gate_status"] = "fail"
                with self.assertRaises(AdmissionError):
                    prediction_inputs(manifest)

    def test_static_later_context_can_run_t_but_after_cutoff_text_cannot(self):
        manifest = fixture()
        manifest["query"]["block_index"] = 2
        manifest["gaze"]["block_index"] = 2
        result = prediction_inputs(manifest)
        self.assertEqual(result["effective_arms"], {"T": "T", "P": "P", "Q": "P"})
        self.assertEqual(result["gaze_reason"], "LATER_BLOCK_GAZE")
        manifest["text"]["available_at"] = "2026-12-03T00:00:11Z"
        with self.assertRaises(AdmissionError):
            prediction_inputs(manifest)

    def test_duplicate_support_and_unordered_boundary_are_invalid(self):
        manifest = fixture()
        manifest["history"].append(deepcopy(manifest["history"][0]))
        with self.assertRaises(AdmissionError):
            prediction_inputs(manifest)
        manifest = fixture()
        manifest["history"][0]["answered"] = 2
        with self.assertRaises(AdmissionError):
            prediction_inputs(manifest)
        manifest = fixture()
        manifest["boundary"]["first_question_release_sequence"] = 10
        with self.assertRaises(AdmissionError):
            prediction_inputs(manifest)


class SequentialAdmissionTests(unittest.TestCase):
    def test_admits_current_and_past_with_distinct_spans_and_filters_future(self):
        report = check_sequential(sequential_fixture())
        self.assertEqual(report["effective_arms"], {"T": "T", "P": "P", "Q": "Q"})
        self.assertEqual(report["text_reasons"], ["ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        self.assertEqual(report["gaze_reasons"], ["ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        t, p, q = (report["model_inputs"][arm] for arm in ("T", "P", "Q"))
        self.assertEqual(t, {
            "context": "The next reading opens.", "target_start": 4, "target_end": 8,
            "prior_reading": [{"block_index": 1, "context": "Early winds gather."}],
        })
        self.assertEqual(p["history"], {"independent_anchor": {"correct": 1, "answered": 1}})
        gaze = q.pop("gaze")
        self.assertEqual([(row["block_index"], row["target_start"], row["target_end"]) for row in gaze],
                         [(1, 0, 5), (2, 4, 8)])
        self.assertEqual(q, p)
        self.assertNotIn("Hidden future static text.", json.dumps(report["model_inputs"]))

    def test_gaze_rejections_fall_back_to_the_exact_p(self):
        cases = (
            ("AFTER_BLOCK_CUTOFF", "event_sequence", 15),
            ("AFTER_BLOCK_CUTOFF", "available_at", event(16, 0)["at"]),
            ("GAZE_TIMING_UNKNOWN", "available_at", None),
            ("GAZE_TIMING_UNKNOWN", "observed_ended_at", None),
            ("OUTSIDE_READING_WINDOW", "observed_ended_at", event(16, 0)["at"]),
            ("OUTSIDE_READING_WINDOW", "observed_started_at", event(14, 0)["at"]),
            ("GAZE_TIME_ORDER_INVALID", "available_at", event(12, 0)["at"]),
            ("GAZE_BINDING_MISMATCH", "reader_id", "other-reader"),
            ("GAZE_BINDING_MISMATCH", "session_id", "other-session"),
            ("GAZE_BINDING_MISMATCH", "item_id", "item-1"),
            ("GAZE_BINDING_MISMATCH", "target_end", 9),
            ("GAZE_BINDING_MISMATCH", "layout_id", "other-layout"),
            ("GAZE_PROVENANCE_UNKNOWN", "provenance", "unknown"),
            ("UNAUTHORIZED_GAZE", "authorized", False),
            ("QUALITY_FAIL", "gate_status", "fail"),
            ("QUALITY_GATE_NOT_INDEPENDENT", "gate_basis", "query_correctness"),
            ("CLOCK_BINDING_UNKNOWN", "clock_binding", "unknown"),
            ("LAYOUT_BINDING_UNKNOWN", "layout_binding", "unknown"),
        )
        for reason, field, value in cases:
            with self.subTest(field=field, value=value):
                manifest = sequential_fixture()
                gaze = manifest["gazes"][1]
                gaze[field] = value
                manifest["gazes"] = [gaze]
                result = check_sequential(manifest)
                self.assertEqual(result["gaze_reasons"], [reason])
                self.assertEqual(result["effective_arms"]["Q"], "P")
                self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])

    def test_missing_gaze_and_missing_p_support(self):
        manifest = sequential_fixture()
        manifest["gazes"] = []
        result = check_sequential(manifest)
        self.assertEqual(result["gaze_reasons"], ["NOT_COLLECTED"])
        self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])
        manifest = sequential_fixture()
        manifest["history"][0]["session_id"] = manifest["query"]["session_id"]
        result = check_sequential(manifest)
        self.assertEqual(result["history_reasons"], ["SAME_SESSION_HISTORY"])
        self.assertEqual(result["gaze_reason"], "Q_COLD_START_UNVALIDATED")
        self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])
        self.assertIs(result["model_inputs"]["P"], result["model_inputs"]["T"])

    def test_rejects_bad_or_unavailable_current_text_and_query_binding(self):
        for field, value in (
            ("context", "Different text"), ("available_at", None),
            ("available_at", event(16, 0)["at"]), ("event_sequence", 15),
            ("available_at", event(0, 0)["at"]), ("reader_id", "other-reader"),
            ("session_id", "other-session"),
        ):
            with self.subTest(field=field, value=value):
                manifest = sequential_fixture()
                manifest["texts"][1][field] = value
                with self.assertRaisesRegex(AdmissionError, "target text"):
                    check_sequential(manifest)
        manifest = sequential_fixture()
        manifest["query"]["sense_family"] = "wrong-sense"
        with self.assertRaisesRegex(AdmissionError, "target binding"):
            check_sequential(manifest)

    def test_cannot_promote_static_future_material_by_backdating(self):
        manifest = sequential_fixture()
        manifest["texts"][2].update(available_at=event(2, 0)["at"], event_sequence=2)
        manifest["gazes"][2].update(
            observed_started_at=event(2, 0)["at"], observed_ended_at=event(3, 0)["at"],
            available_at=event(5, 0)["at"], event_sequence=4,
        )
        report = check_sequential(manifest)
        self.assertEqual(report["text_reasons"][-1], "FUTURE_BLOCK")
        self.assertEqual(report["gaze_reasons"][-1], "FUTURE_BLOCK")
        self.assertNotIn("Hidden future static text.", json.dumps(report["model_inputs"]))
        manifest["texts"].pop()
        manifest["gazes"].pop()
        no_future = check_sequential(manifest)
        self.assertEqual(report["model_inputs"], no_future["model_inputs"])
        self.assertEqual(report["effective_arms"], no_future["effective_arms"])

    def test_past_gaze_needs_admitted_source_text_and_past_post_answer_gaze_is_rejected(self):
        manifest = sequential_fixture()
        manifest["texts"].pop(0)
        report = check_sequential(manifest)
        self.assertEqual(report["gaze_reasons"], ["SOURCE_TEXT_NOT_ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        self.assertEqual(report["model_inputs"]["T"]["prior_reading"], [])
        manifest = sequential_fixture()
        manifest["gazes"][0].update(
            observed_started_at=event(8, 0)["at"], observed_ended_at=event(9, 0)["at"],
            available_at=event(10, 0)["at"], event_sequence=9,
        )
        report = check_sequential(manifest)
        self.assertEqual(report["gaze_reasons"], ["OUTSIDE_READING_WINDOW", "ADMITTED", "FUTURE_BLOCK"])
        manifest = sequential_fixture()
        manifest["gazes"][0].update(available_at=event(8, 0)["at"], event_sequence=8)
        report = check_sequential(manifest)
        self.assertEqual(report["gaze_reasons"], ["GAZE_AFTER_SOURCE_REVEAL", "ADMITTED", "FUTURE_BLOCK"])

    def test_past_text_claimed_available_after_its_own_reveal_is_excluded(self):
        manifest = sequential_fixture()
        manifest["texts"][0].update(available_at=event(8, 0)["at"], event_sequence=8)
        report = check_sequential(manifest)
        self.assertEqual(report["text_reasons"], ["TEXT_AFTER_SOURCE_REVEAL", "ADMITTED", "FUTURE_BLOCK"])
        self.assertEqual(report["gaze_reasons"], ["SOURCE_TEXT_NOT_ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        self.assertEqual(report["model_inputs"]["T"]["prior_reading"], [])

    def test_event_sequence_must_agree_with_the_trusted_wall_clock(self):
        manifest = sequential_fixture()
        manifest["gazes"][1].update(available_at=event(13, 0)["at"], event_sequence=14)
        result = check_sequential(manifest)
        self.assertEqual(result["gaze_reasons"], ["ADMITTED", "GAZE_TIME_ORDER_INVALID", "FUTURE_BLOCK"])
        # The timestamp parser may truncate the seventh digit. Reject that
        # precision rather than treating a late feature as a wall-clock tie.
        manifest["gazes"][1]["available_at"] = "2026-12-03T00:00:15.0000001Z"
        with self.assertRaises(AdmissionError):
            check_sequential(manifest)

    def test_separate_sessions_cannot_reuse_a_schedule_pin_or_gaze(self):
        original = sequential_fixture()
        manifest = deepcopy(original)
        manifest["schedule"]["session_id"] = "new-session"
        manifest["query"]["session_id"] = "new-session"
        for text in manifest["texts"]:
            text["session_id"] = "new-session"
        with self.assertRaisesRegex(AdmissionError, "schedule digest"):
            prediction_inputs(manifest, schedule_sha256=schedule_digest(original["schedule"]))
        result = check_sequential(manifest)
        self.assertEqual(result["gaze_reasons"], ["GAZE_BINDING_MISMATCH", "GAZE_BINDING_MISMATCH", "FUTURE_BLOCK"])
        self.assertIs(result["model_inputs"]["Q"], result["model_inputs"]["P"])

    def test_projected_gaze_is_independent_of_the_proposed_manifest(self):
        manifest = sequential_fixture()
        result = check_sequential(manifest)
        manifest["gazes"][0]["values"]["confidence"] = "private"
        values = result["model_inputs"]["Q"]["gaze"][0]["values"]
        self.assertEqual(values, {"dwell_ms": 125.0, "fixation_count": 1})

    def test_schedule_pin_and_order_are_enforced(self):
        manifest = sequential_fixture()
        digest = schedule_digest(manifest["schedule"])
        manifest["schedule"]["blocks"][0]["layout_id"] = "other-layout"
        with self.assertRaisesRegex(AdmissionError, "schedule digest"):
            prediction_inputs(manifest, schedule_sha256=digest)
        with self.assertRaisesRegex(AdmissionError, "trusted schedule digest"):
            prediction_inputs(sequential_fixture())
        for field, value in (
            ("opened", event(7, 11)), ("completed", event(14, 11)),
            ("completed", None), ("opened", None),
        ):
            with self.subTest(field=field, value=value):
                manifest = sequential_fixture()
                manifest["schedule"]["blocks"][1][field] = value
                with self.assertRaises(AdmissionError):
                    check_sequential(manifest)
        manifest = sequential_fixture()
        manifest["schedule"]["blocks"].reverse()
        with self.assertRaises(AdmissionError):
            check_sequential(manifest)

    def test_future_block_may_be_unopened_but_target_cannot_be(self):
        manifest = sequential_fixture()
        future = manifest["schedule"]["blocks"][2]
        future.update(opened=None, completed=None, freeze=None)
        future["targets"][0].update(revealed=None, answer_locked=None)
        result = check_sequential(manifest)
        self.assertEqual(result["gaze_reasons"], ["ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        manifest["query"].update(
            {key: future["targets"][0][key] for key in ("item_id", "form_group", "article_group", "sense_family")},
            context_sha256=future["context_sha256"], block_index=3,
        )
        with self.assertRaisesRegex(AdmissionError, "target requires"):
            check_sequential(manifest)

    def test_freeze_precedes_first_reveal_even_for_later_question_in_same_block(self):
        manifest = sequential_fixture()
        block = manifest["schedule"]["blocks"][1]
        block["targets"].append({
            **block["targets"][0], "item_id": "second-item",
            "revealed": event(19, 19), "answer_locked": event(20, 20),
        })
        block["freeze"] = event(17, 17)
        with self.assertRaises(AdmissionError):
            check_sequential(manifest)
        block["freeze"] = event(15, 15)
        manifest["query"]["item_id"] = "second-item"
        result = check_sequential(manifest)
        self.assertEqual(result["gaze_reasons"], ["ADMITTED", "GAZE_BINDING_MISMATCH", "FUTURE_BLOCK"])

    def test_block_freeze_can_project_a_later_question_before_any_reveal_or_lock(self):
        manifest = sequential_fixture()
        block = manifest["schedule"]["blocks"][1]
        block["targets"].append({
            **block["targets"][0], "item_id": "second-item", "target_start": 9, "target_end": 16,
            "revealed": event(19, 19), "answer_locked": event(20, 20),
        })
        manifest["query"]["item_id"] = "second-item"
        manifest["gazes"][1].update(item_id="second-item", target_start=9, target_end=16)
        full = check_sequential(manifest)
        for later in manifest["schedule"]["blocks"][1:]:
            if later["block_index"] > 2:
                later.update(opened=None, completed=None, freeze=None)
            for target in later["targets"]:
                target.update(revealed=None, answer_locked=None)
        prefix = check_sequential(manifest)
        self.assertEqual(prefix, full)
        self.assertEqual(prefix["gaze_reasons"], ["ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        self.assertEqual(prefix["model_inputs"]["T"]["target_start"], 9)
        block["freeze"] = None
        with self.assertRaisesRegex(AdmissionError, "target requires"):
            check_sequential(manifest)

    def test_leakage_fields_reject_even_on_future_sources(self):
        for fields, secret in (
            (("texts", 2), "static_future_text"),
            (("gazes", 2), "answer"),
            (("gazes", 2, "values"), "confidence"),
            (("schedule", "blocks", 2, "targets", 0), "feedback"),
            (("query",), "outcome"),
        ):
            with self.subTest(fields=fields, secret=secret):
                manifest = sequential_fixture()
                location = manifest
                for field in fields:
                    location = location[field]
                location[secret] = "private"
                with self.assertRaisesRegex(AdmissionError, "unsupported fields"):
                    check_sequential(manifest)

    def test_cli_stdin_omits_payloads_and_requires_schedule_pin(self):
        script = Path(__file__).with_name("verify_prediction_schema.py")
        manifest = sequential_fixture()
        command = [sys.executable, "-X", "utf8", "-B", str(script), "--manifest", "-"]
        result = subprocess.run(
            command + ["--schedule-sha256", schedule_digest(manifest["schedule"])],
            input=json.dumps(manifest), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["effective_arms"]["Q"], "Q")
        self.assertEqual(summary["gaze_reasons"], ["ADMITTED", "ADMITTED", "FUTURE_BLOCK"])
        self.assertNotIn("model_inputs", summary)
        self.assertNotIn("Hidden future static text.", result.stdout)
        missing = subprocess.run(
            command, input=json.dumps(manifest), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("trusted schedule digest", missing.stderr)


if __name__ == "__main__":
    unittest.main()
