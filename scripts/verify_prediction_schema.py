"""Check a proposed T/P/Q manifest or audit a portable v1 record, offline.

A manifest declares lineage and gate evidence. This checker cannot establish
their authenticity, validate an instrument, or produce predictions. The CLI
prints only aggregate decisions and never prints inputs, answer keys or labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from bisect import bisect_left
from datetime import datetime
from operator import itemgetter
from pathlib import Path

MANIFEST_VERSION = "lexigaze-tpq-admission-draft-v1"
SEQUENTIAL_MANIFEST_VERSION = "lexigaze-tpq-admission-sequential-v2"
RECORD_VERSION = "lexigaze-reading-record-v1"
MAX_JSON_BYTES = 256 * 1024
CONTENT_GROUPS = {"item_id", "form_group", "article_group", "sense_family", "context_sha256"}
QUERY_KEYS = CONTENT_GROUPS | {"reader_id", "session_id", "block_index"}
TEXT_PAYLOAD = {"context", "target_start", "target_end"}
ENCOUNTER_KEYS = {"reader_id", "session_id"}
SOURCE_BLOCK_KEYS = ENCOUNTER_KEYS | {"block_index", "context_sha256"}
TARGET_GROUPS = CONTENT_GROUPS - {"context_sha256"}
GAZE_BINDING_KEYS = {"session_id", "item_id", "block_index", "context_sha256",
                     "target_start", "target_end", "layout_id"}
GAZE_TIMES = {"observed_started_at", "observed_ended_at", "available_at", "event_sequence"}
GAZE_FIELDS = GAZE_BINDING_KEYS | GAZE_TIMES | {
    "capture_id", "provenance", "authorized", "clock_binding", "layout_binding", "gate_version",
    "gate_basis", "gate_status", "values",
}
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
SEQUENTIAL_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


class AdmissionError(ValueError):
    """A structural or baseline rejection, with a safe-to-print message."""


def _need(condition, message):
    if not condition:
        raise AdmissionError(message)


def _object(value, fields, label):
    _need(isinstance(value, dict) and set(value) == fields, f"{label} has missing or unsupported fields")


def _identifier(value, label):
    _need(isinstance(value, str) and bool(value.strip()), f"{label} must be a nonempty identifier")


def _integer(value, label, minimum=0):
    _need(type(value) is int and value >= minimum, f"{label} must be an integer >= {minimum}")
    return value


def _time(value, label):
    _need(isinstance(value, str) and TIMESTAMP.fullmatch(value), f"{label} must be a timezone-aware timestamp")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise AdmissionError(f"{label} is not a valid timestamp") from None


def _hash(value, label):
    _need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"{label} must be a lowercase SHA-256 digest")


def _text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sequential_time(value, label):
    _need(isinstance(value, str) and SEQUENTIAL_TIMESTAMP.fullmatch(value),
          f"{label} must be a timezone-aware timestamp with at most six fractional digits")
    return _time(value, label)


def _input_time(part, label, clock=_time):
    available = clock(part["available_at"], f"{label}.available_at")
    sequence = _integer(part["event_sequence"], f"{label}.event_sequence")
    return available, sequence


def _check_query(query, label):
    for field in QUERY_KEYS - {"block_index", "context_sha256"}:
        _identifier(query[field], f"{label}.{field}")
    _hash(query["context_sha256"], f"{label}.context_sha256")
    _integer(query["block_index"], f"{label}.block_index", 1)


def _history_candidate(item, query, cutoff, snapshot, timeline=None):
    _object(
        item,
        QUERY_KEYS | {"record_id", "source", "provenance", "authorized", "answer_locked_at",
                      "available_at", "event_sequence", "answered", "correct"},
        "history row",
    )
    _check_query(item, "history")
    _identifier(item["record_id"], "history.record_id")
    _need(item["source"] in ("independent_anchor", "prior_objective_history"), "unsupported history source")
    _need(type(item["authorized"]) is bool, "history.authorized must be a boolean")
    answered = _integer(item["answered"], "history.answered", 1)
    correct = _integer(item["correct"], "history.correct")
    _need(answered == 1 and correct <= answered, "each history row must represent one locked response")
    if item["provenance"] != "controlled_verified":
        return "HISTORY_PROVENANCE_UNKNOWN"
    if not item["authorized"]:
        return "UNAUTHORIZED_HISTORY"
    if item["reader_id"] != query["reader_id"]:
        return "READER_MISMATCH"
    if item["session_id"] == query["session_id"]:
        return "SAME_SESSION_HISTORY"
    if any(item[field] is None for field in ("answer_locked_at", "available_at", "event_sequence")):
        return "HISTORY_TIMING_UNKNOWN"
    clock = _sequential_time if timeline is not None else _time
    available, sequence = _input_time(item, "history", clock)
    locked = clock(item["answer_locked_at"], "history.answer_locked_at")
    if locked > cutoff or available > cutoff or sequence >= snapshot:
        return "POST_CUTOFF_HISTORY"
    if locked > available:
        return "HISTORY_TIME_ORDER_INVALID"
    if timeline is not None:
        if locked >= timeline[0][0]:
            return "HISTORY_NOT_PRIOR_SESSION"
        if not _consistent_time((available, sequence), timeline):
            return "HISTORY_TIME_ORDER_INVALID"
    if any(item[key] == query[key] for key in CONTENT_GROUPS):
        return "SUPPORT_QUERY_FAMILY_OVERLAP"
    return "ADMITTED"


def _check_gaze(gaze, fields):
    _object(gaze, fields, "gaze")
    _identifier(gaze["capture_id"], "gaze.capture_id")
    _need(type(gaze["authorized"]) is bool, "gaze.authorized must be a boolean")
    _integer(gaze["block_index"], "gaze.block_index", 1)
    _integer(gaze["target_start"], "gaze.target_start")
    _integer(gaze["target_end"], "gaze.target_end", 1)
    values = gaze["values"]
    _object(values, {"dwell_ms", "fixation_count"}, "gaze.values")
    dwell = values["dwell_ms"]
    _need(type(dwell) in (int, float) and dwell >= 0 and (type(dwell) is int or math.isfinite(dwell)),
          "gaze.values.dwell_ms must be a finite nonnegative number")
    _integer(values["fixation_count"], "gaze.values.fixation_count")


def _gaze_provenance(gaze):
    if gaze["provenance"] != "controlled_verified":
        return "GAZE_PROVENANCE_UNKNOWN"
    if not gaze["authorized"]:
        return "UNAUTHORIZED_GAZE"
    if gaze["clock_binding"] != "verified":
        return "CLOCK_BINDING_UNKNOWN"
    if gaze["layout_binding"] != "verified":
        return "LAYOUT_BINDING_UNKNOWN"
    if any(gaze[field] is None for field in GAZE_TIMES):
        return "GAZE_TIMING_UNKNOWN"
    return "ADMITTED"


def _gaze_quality(gaze, gate_version):
    if not gate_version or gaze["gate_version"] != gate_version:
        return "QUALITY_GATE_VERSION_MISMATCH"
    if gaze["gate_basis"] != "independent_sensing_error":
        return "QUALITY_GATE_NOT_INDEPENDENT"
    if gaze["gate_status"] == "fail":
        return "QUALITY_FAIL"
    if gaze["gate_status"] != "pass":
        return "QUALITY_UNKNOWN"
    return "ADMITTED"


def _gaze_candidate(gaze, query, text, window, boundary, cutoff, snapshot):
    if gaze is None:
        return "NOT_COLLECTED"
    binding = {
        "session_id": query["session_id"],
        "item_id": query["item_id"],
        "block_index": query["block_index"],
        "context_sha256": query["context_sha256"],
        "target_start": text["target_start"],
        "target_end": text["target_end"],
        "layout_id": window["layout_id"] if window is not None else None,
    }
    _check_gaze(gaze, GAZE_FIELDS)
    if window is None:
        return "READING_WINDOW_UNKNOWN"
    if any(gaze[key] != value for key, value in binding.items()):
        return "GAZE_BINDING_MISMATCH"
    if query["block_index"] != 1:
        return "LATER_BLOCK_GAZE"
    provenance = _gaze_provenance(gaze)
    if provenance != "ADMITTED":
        return provenance
    start = _time(gaze["observed_started_at"], "gaze.observed_started_at")
    end = _time(gaze["observed_ended_at"], "gaze.observed_ended_at")
    available, sequence = _input_time(gaze, "gaze")
    reading_start = _time(window["started_at"], "reading_window.started_at")
    reading_end = _time(window["ended_at"], "reading_window.ended_at")
    if reading_end > cutoff or end > cutoff or available > cutoff or sequence >= snapshot:
        return "AFTER_GLOBAL_CUTOFF"
    if not reading_start <= start <= end <= reading_end or end > available:
        return "OUTSIDE_READING_WINDOW"
    return _gaze_quality(gaze, boundary["gaze_gate_version"])


def _history_inputs(history, query, cutoff, snapshot, timeline=None):
    _need(isinstance(history, list), "history must be a list")
    accepted = {}
    seen = set()
    history_reasons = []
    for item in history:
        reason = _history_candidate(item, query, cutoff, snapshot, timeline)
        record_id = item["record_id"]
        _need(record_id not in seen, "duplicate history record")
        seen.add(record_id)
        history_reasons.append(reason)
        if reason == "ADMITTED":
            bucket = accepted.setdefault(item["source"], {"correct": 0, "answered": 0})
            bucket["correct"] += item["correct"]
            bucket["answered"] += item["answered"]
    return accepted, history_reasons or ["NO_PERSONAL_SUPPORT"]


def _global_prediction_inputs(manifest):
    _object(manifest, {"schema_version", "query", "boundary", "text", "reading_window", "history", "gaze"},
            "prediction manifest")
    _need(manifest["schema_version"] == MANIFEST_VERSION, "unsupported prediction manifest version")
    query = manifest["query"]
    _object(query, QUERY_KEYS, "query")
    _check_query(query, "query")
    boundary = manifest["boundary"]
    _object(boundary, {"first_question_cutoff_at", "snapshot_sequence", "first_question_release_sequence",
                       "gaze_gate_version"}, "boundary")
    cutoff = _time(boundary["first_question_cutoff_at"], "first_question_cutoff_at")
    snapshot = _integer(boundary["snapshot_sequence"], "snapshot_sequence")
    release = _integer(boundary["first_question_release_sequence"], "first_question_release_sequence")
    _need(snapshot < release, "feature snapshot must precede release of the first question")
    if boundary["gaze_gate_version"] is not None:
        _identifier(boundary["gaze_gate_version"], "boundary.gaze_gate_version")

    text = manifest["text"]
    _object(text, TEXT_PAYLOAD | {"available_at", "event_sequence"}, "text")
    context = text["context"]
    _need(isinstance(context, str) and _text_digest(context) == query["context_sha256"],
          "query context hash does not match text")
    target_start = _integer(text["target_start"], "text.target_start")
    target_end = _integer(text["target_end"], "text.target_end", 1)
    _need(target_start < target_end <= len(context), "text target offsets must select a span in context")
    text_available, text_sequence = _input_time(text, "text")
    _need(text_available <= cutoff and text_sequence < snapshot, "text must be frozen before the global cutoff")

    window = manifest["reading_window"]
    if window is not None:
        _object(window, {"layout_id", "started_at", "ended_at"}, "reading_window")
        _identifier(window["layout_id"], "reading_window.layout_id")
        window_start = _time(window["started_at"], "reading_window.started_at")
        window_end = _time(window["ended_at"], "reading_window.ended_at")
        _need(window_start <= window_end, "reading window start exceeds its end")

    accepted, history_reasons = _history_inputs(manifest["history"], query, cutoff, snapshot)
    gaze = manifest["gaze"]
    gaze_reason = _gaze_candidate(gaze, query, text, window, boundary, cutoff, snapshot)
    t_input = {key: text[key] for key in sorted(TEXT_PAYLOAD)}
    p_arm, p_input = ("P", {**t_input, "history": accepted}) if accepted else ("T", t_input)
    if gaze_reason == "ADMITTED" and p_arm == "T":
        gaze_reason = "Q_COLD_START_UNVALIDATED"
    q_arm, q_input = ("Q", {**p_input, "gaze": dict(gaze["values"])}) if gaze_reason == "ADMITTED" else (p_arm, p_input)
    return {
        "effective_arms": {"T": "T", "P": p_arm, "Q": q_arm},
        "model_inputs": {"T": t_input, "P": p_input, "Q": q_input},
        "history_reasons": history_reasons,
        "gaze_reason": gaze_reason,
    }


def _before(left, right):
    """Require consistent wall time and server order, including wall-clock ties."""
    return left[0] <= right[0] and left[1] < right[1]


def _consistent_time(event, timeline):
    at, sequence = event
    index = bisect_left(timeline, sequence, key=itemgetter(1))
    if index < len(timeline) and timeline[index][1] == sequence:
        return at == timeline[index][0]
    return (index == 0 or timeline[index - 1][0] <= at) and (
        index == len(timeline) or at <= timeline[index][0]
    )


def _schedule_events(blocks):
    """Validate the single chronological prefix of observed schedule events."""
    timeline = []
    pending = False
    for block in blocks:
        events = [block["opened"], block["completed"], block["freeze"]]
        for target in block["targets"].values():
            events.extend((target["revealed"], target["answer_locked"]))
        for event in events:
            if event is None:
                pending = True
                continue
            _need(not pending and (not timeline or _before(timeline[-1], event)),
                  "scheduled events must form a continuous prefix in wall time and sequence")
            timeline.append(event)
    return timeline


def _scheduled_event(value):
    if value is None:
        return None
    _object(value, {"at", "event_sequence"}, "scheduled event")
    return _sequential_time(value["at"], "scheduled event.at"), _integer(
        value["event_sequence"], "scheduled event.event_sequence"
    )


def _check_source_block(source, label):
    for key in ENCOUNTER_KEYS:
        _identifier(source[key], f"{label}.{key}")
    _integer(source["block_index"], f"{label}.block_index", 1)
    _hash(source["context_sha256"], f"{label}.context_sha256")


def _read_schedule(schedule, expected_digest):
    _hash(expected_digest, "trusted schedule digest")
    _object(schedule, ENCOUNTER_KEYS | {"provenance", "gaze_gate_version", "blocks"}, "schedule")
    canonical = json.dumps(schedule, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    _need(_text_digest(canonical) == expected_digest, "schedule digest does not match trusted schedule")
    _need(schedule["provenance"] == "controlled_verified", "schedule provenance must be controlled_verified")
    for key in ENCOUNTER_KEYS:
        _identifier(schedule[key], f"schedule.{key}")
    if schedule["gaze_gate_version"] is not None:
        _identifier(schedule["gaze_gate_version"], "schedule.gaze_gate_version")
    _need(isinstance(schedule["blocks"], list) and schedule["blocks"], "schedule must contain reading blocks")

    blocks = {}
    seen_items = set()
    block_events = ("opened", "completed", "freeze")
    target_fields = TARGET_GROUPS | {"target_start", "target_end", "revealed", "answer_locked"}
    for index, block in enumerate(schedule["blocks"], 1):
        _object(block, {"block_index", "context_sha256", "layout_id", "targets"} | set(block_events), "scheduled block")
        _need(_integer(block["block_index"], "schedule.block_index", 1) == index,
              "scheduled blocks must be contiguous and in order")
        _hash(block["context_sha256"], "schedule.context_sha256")
        _identifier(block["layout_id"], "schedule.layout_id")
        _need(isinstance(block["targets"], list) and block["targets"], "scheduled block must contain targets")

        targets = {}
        for target in block["targets"]:
            _object(target, target_fields, "scheduled target")
            for key in TARGET_GROUPS:
                _identifier(target[key], f"scheduled target.{key}")
            item_id = target["item_id"]
            _need(item_id not in seen_items, "duplicate scheduled target item")
            seen_items.add(item_id)
            start, end = target["target_start"], target["target_end"]
            if start is not None or end is not None:
                _need(_integer(start, "scheduled target.target_start") <
                      _integer(end, "scheduled target.target_end", 1), "scheduled target span is out of order")
            targets[item_id] = {**target, "revealed": _scheduled_event(target["revealed"]),
                                "answer_locked": _scheduled_event(target["answer_locked"])}

        blocks[index] = {
            **block,
            **{key: _scheduled_event(block[key]) for key in block_events},
            "targets": targets,
            "first_reveal": next(iter(targets.values()))["revealed"],
        }
    return blocks, _schedule_events(blocks.values())


def _text_source(text, query, blocks, cutoff, timeline):
    _object(text, SOURCE_BLOCK_KEYS | {"context", "available_at", "event_sequence"}, "source text")
    _check_source_block(text, "source text")
    _need(isinstance(text["context"], str), "source text context must be a string")
    index = text["block_index"]
    if index not in blocks:
        return "UNKNOWN_SOURCE_BLOCK"
    if index > query["block_index"]:
        return "FUTURE_BLOCK"
    block = blocks[index]
    if (any(text[key] != query[key] for key in ENCOUNTER_KEYS) or
            text["context_sha256"] != block["context_sha256"] or
            _text_digest(text["context"]) != block["context_sha256"]):
        return "TEXT_BINDING_MISMATCH"
    if text["available_at"] is None or text["event_sequence"] is None:
        return "TEXT_TIMING_UNKNOWN"
    available = _input_time(text, "source text", _sequential_time)
    if available != block["opened"] and not _before(block["opened"], available):
        return "TEXT_BEFORE_UNLOCK"
    if not _before(available, cutoff):
        return "AFTER_BLOCK_CUTOFF"
    first_reveal = block["first_reveal"]
    if first_reveal is not None and not _before(available, first_reveal):
        return "TEXT_AFTER_SOURCE_REVEAL"
    if not _consistent_time(available, timeline):
        return "TEXT_TIME_ORDER_INVALID"
    if any(target["target_end"] is not None and target["target_end"] > len(text["context"])
           for target in block["targets"].values()):
        return "TEXT_TARGET_OUT_OF_BOUNDS"
    return "ADMITTED"


def _gaze_source(gaze, query, blocks, texts, cutoff, timeline, gate_version):
    _check_gaze(gaze, GAZE_FIELDS | {"reader_id"})
    _check_source_block(gaze, "gaze")
    for key in ("layout_id", "item_id"):
        _identifier(gaze[key], f"gaze.{key}")
    index = gaze["block_index"]
    if index not in blocks:
        return "UNKNOWN_SOURCE_BLOCK"
    if index > query["block_index"]:
        return "FUTURE_BLOCK"
    block = blocks[index]
    target = block["targets"].get(gaze["item_id"])
    if (any(gaze[key] != query[key] for key in ENCOUNTER_KEYS) or
            any(gaze[key] != block[key] for key in ("layout_id", "context_sha256")) or
            target is None or any(gaze[key] != target[key] for key in ("target_start", "target_end")) or
            (index == query["block_index"] and gaze["item_id"] != query["item_id"])):
        return "GAZE_BINDING_MISMATCH"
    if index not in texts:
        return "SOURCE_TEXT_NOT_ADMITTED"
    provenance = _gaze_provenance(gaze)
    if provenance != "ADMITTED":
        return provenance
    start = _sequential_time(gaze["observed_started_at"], "gaze.observed_started_at")
    end = _sequential_time(gaze["observed_ended_at"], "gaze.observed_ended_at")
    available = _input_time(gaze, "gaze", _sequential_time)
    if not block["opened"][0] <= start <= end <= block["completed"][0]:
        return "OUTSIDE_READING_WINDOW"
    if end > available[0] or not _before(block["opened"], available):
        return "GAZE_TIME_ORDER_INVALID"
    if not _before(available, cutoff):
        return "AFTER_BLOCK_CUTOFF"
    first_reveal = block["first_reveal"]
    if first_reveal is not None and not _before(available, first_reveal):
        return "GAZE_AFTER_SOURCE_REVEAL"
    if not _consistent_time(available, timeline):
        return "GAZE_TIME_ORDER_INVALID"
    return _gaze_quality(gaze, gate_version)


def _sequential_prediction_inputs(manifest, schedule_sha256):
    _object(manifest, {"schema_version", "query", "schedule", "texts", "history", "gazes"}, "prediction manifest")
    query = manifest["query"]
    _object(query, QUERY_KEYS, "query")
    _check_query(query, "query")
    schedule = manifest["schedule"]
    blocks, timeline = _read_schedule(schedule, schedule_sha256)
    target_block = blocks.get(query["block_index"])
    _need(target_block is not None and all(query[key] == schedule[key] for key in ENCOUNTER_KEYS),
          "query encounter does not match the trusted schedule")
    target = target_block["targets"].get(query["item_id"])
    _need(target is not None and query["context_sha256"] == target_block["context_sha256"] and
          all(query[key] == target[key] for key in TARGET_GROUPS), "query target binding does not match the schedule")
    cutoff = target_block["freeze"]
    _need(cutoff is not None, "target requires completed reading and a block freeze")

    _need(isinstance(manifest["texts"], list), "texts must be a list")
    texts, text_reasons = {}, []
    target_text_reason = "NOT_COLLECTED"
    for text in manifest["texts"]:
        reason = _text_source(text, query, blocks, cutoff, timeline)
        index = text["block_index"]
        text_reasons.append(reason)
        if index == query["block_index"]:
            target_text_reason = reason
        if reason == "ADMITTED":
            _need(index not in texts, "duplicate admitted source text")
            texts[index] = text["context"]
    index = query["block_index"]
    _need(index in texts, f"target text not admitted: {target_text_reason}")
    t_input = {
        "context": texts[index],
        "target_start": target["target_start"],
        "target_end": target["target_end"],
        "prior_reading": [{"block_index": source, "context": context} for source, context in sorted(texts.items())
                          if source < index],
    }
    history, history_reasons = _history_inputs(manifest["history"], query, *cutoff, timeline=timeline)
    p_arm, p_input = ("P", {**t_input, "history": history}) if history else ("T", t_input)

    _need(isinstance(manifest["gazes"], list), "gazes must be a list")
    admitted_gaze, gaze_reasons, captures = [], [], set()
    for gaze in manifest["gazes"]:
        reason = _gaze_source(gaze, query, blocks, texts, cutoff, timeline, schedule["gaze_gate_version"])
        gaze_reasons.append(reason)
        if reason == "ADMITTED":
            _need(gaze["capture_id"] not in captures, "duplicate admitted gaze capture")
            captures.add(gaze["capture_id"])
            admitted_gaze.append({
                "block_index": gaze["block_index"],
                "target_start": gaze["target_start"],
                "target_end": gaze["target_end"],
                "values": dict(gaze["values"]),
            })
    gaze_reason = "NOT_COLLECTED"
    q_arm, q_input = p_arm, p_input
    if admitted_gaze and p_arm == "P":
        gaze_reason = "ADMITTED"
        q_arm, q_input = "Q", {**p_input, "gaze": admitted_gaze}
    elif admitted_gaze:
        gaze_reason = "Q_COLD_START_UNVALIDATED"
    elif gaze_reasons:
        gaze_reason = "NO_QUALIFIED_GAZE"
    return {
        "effective_arms": {"T": "T", "P": p_arm, "Q": q_arm},
        "model_inputs": {"T": t_input, "P": p_input, "Q": q_input},
        "text_reasons": text_reasons,
        "history_reasons": history_reasons,
        "gaze_reasons": gaze_reasons or ["NOT_COLLECTED"],
        "gaze_reason": gaze_reason,
    }


def prediction_inputs(manifest, *, schedule_sha256=None):
    """Project allowlisted inputs for the manifest version; Q fallback reuses P."""
    if isinstance(manifest, dict) and manifest.get("schema_version") == SEQUENTIAL_MANIFEST_VERSION:
        return _sequential_prediction_inputs(manifest, schedule_sha256)
    _need(schedule_sha256 is None, "trusted schedule digest is only used with sequential manifests")
    return _global_prediction_inputs(manifest)


def audit_portable_record(record):
    """Audit the v1 cutoff and ordering. The workspace importer owns full record validation."""
    _object(
        record,
        {"schema_version", "kind", "created_at", "completed_at", "instrument", "measurement", "profile",
         "research_evidence", "import_policy"},
        "portable record",
    )
    _need(record["schema_version"] == RECORD_VERSION and record["kind"] == "completed_example_reading_record",
          "unsupported portable record version or kind")
    _need(record["research_evidence"] is False and record["import_policy"] == "local_file_review_only_not_authenticated",
          "portable record must retain its original evidence and import scope")
    created = _time(record["created_at"], "created_at")
    completed = _time(record["completed_at"], "completed_at")
    instrument = record["instrument"]
    _object(instrument, {"id", "schema_version", "status", "content_sha256", "hash_encoding"}, "instrument")
    _hash(instrument["content_sha256"], "instrument.content_sha256")
    _need(instrument["hash_encoding"] == "utf8_sorted_compact_json", "unsupported instrument hash encoding")
    measurement = record["measurement"]
    _object(measurement, {"first_question_cutoff_at", "predictor_status", "cutoff_scope", "reading_blocks"},
            "measurement")
    _need(measurement["predictor_status"] == "not_collected" and
          measurement["cutoff_scope"] == "timestamp_only_not_qualified_predictor_snapshot",
          "portable record must retain the timestamp-only scope")
    cutoff = _time(measurement["first_question_cutoff_at"], "first_question_cutoff_at")
    blocks = measurement["reading_blocks"]
    _need(isinstance(blocks, list) and len(blocks) == 4, "portable record must contain four reading blocks")
    block_times = []
    previous = created
    for index, block in enumerate(blocks, 1):
        _object(block, {"block_index", "started_at", "cutoff_at", "context_title", "context_text", "content_sha256"},
                "reading block")
        _need(_integer(block["block_index"], "reading block index", 1) == index, "reading blocks are out of order")
        start = _time(block["started_at"], "reading block started_at")
        end = _time(block["cutoff_at"], "reading block cutoff_at")
        _need(previous <= start <= end <= completed, "reading block timestamps are out of order")
        _need(isinstance(block["context_text"], str) and _text_digest(block["context_text"]) == block["content_sha256"],
              "reading block content hash does not match")
        block_times.append((start, end))
        previous = end
    _need(measurement["first_question_cutoff_at"] == blocks[0]["cutoff_at"],
          "global cutoff must equal the first reading block's cutoff")

    profile = record["profile"]
    _need(isinstance(profile, dict), "profile must be an object")
    observations = profile.get("observations")
    _need(isinstance(observations, list) and len(observations) == 10, "portable record must have ten observations")
    previous_review = cutoff
    block_counts = [0, 0, 0, 0]
    idk_count = 0
    for item in observations:
        _need(isinstance(item, dict), "observation must be an object")
        index = _integer(item.get("block_index"), "observation.block_index", 1)
        _need(index <= len(blocks), "observation does not correspond to a reading block")
        start, end = block_times[index - 1]
        lock = _time(item.get("answer_locked_at"), "answer_locked_at")
        review = _time(item.get("review_observed_at"), "review_observed_at")
        next_start = block_times[index][0] if index < len(blocks) else completed
        _need(_time(item.get("reading_started_at"), "reading_started_at") == start and
              _time(item.get("reading_ended_at"), "reading_ended_at") == end and
              item.get("observed_at") == item.get("answer_locked_at") and
              max(end, previous_review) <= lock <= review <= next_start,
              "reading, locked answer and review timestamps are out of order")
        _need(type(item.get("is_idk")) is bool, "observation.is_idk must be boolean")
        if item["is_idk"]:
            _need(item.get("correct") is False and item.get("confidence_observed_at") is None and
                  item.get("confidence_reason") == "idk_not_applicable",
                  "IDK must be an incorrect response with confidence inapplicable")
            idk_count += 1
        else:
            confidence = _time(item.get("confidence_observed_at"), "confidence_observed_at")
            _need(lock <= confidence <= review, "confidence must follow locked answer and precede review")
        block_counts[index - 1] += 1
        previous_review = review
    _need(block_counts == [4, 4, 1, 1], "unexpected number of observations per reading block")

    return {
        "schema_version": RECORD_VERSION,
        "audit_scope": "software_only_cutoff_and_time_order",
        "reading_blocks": len(blocks),
        "observations": len(observations),
        "idk_observations": idk_count,
        "global_cutoff_matches_first_block": True,
        "blocks_started_at_or_after_cutoff": sum(start >= cutoff for start, _ in block_times[1:]),
        "predictor_status": measurement["predictor_status"],
        "research_evidence": False,
        "content_integrity_status": "block_hashes_match",
        "response_provenance_status": "unauthenticated",
        "research_use_admission": "reject",
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def _read_json(source):
    if source == "-":
        data = sys.stdin.buffer.read(MAX_JSON_BYTES + 1)
    else:
        with Path(source).open("rb") as stream:
            data = stream.read(MAX_JSON_BYTES + 1)
    _need(len(data) <= MAX_JSON_BYTES, "input exceeds 256 KiB")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", help="path to a draft T/P/Q manifest, or '-' for stdin")
    inputs.add_argument("--portable-record", help="path to a portable v1 export, or '-' for stdin")
    parser.add_argument("--schedule-sha256", help="independently trusted schedule digest for sequential manifests")
    args = parser.parse_args(argv)
    try:
        if args.manifest:
            result = prediction_inputs(_read_json(args.manifest), schedule_sha256=args.schedule_sha256)
            del result["model_inputs"]
            result["audit_scope"] = "software_only_declared_lineage_and_routing"
            result["provenance_verified_by_checker"] = False
        else:
            _need(args.schedule_sha256 is None, "trusted schedule digest is only used with sequential manifests")
            result = audit_portable_record(_read_json(args.portable_record))
    except AdmissionError as exc:
        parser.exit(2, f"Rejected: {exc}\n")
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "Rejected: failed to read valid UTF-8 JSON\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
