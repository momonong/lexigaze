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
from datetime import datetime
from pathlib import Path

MANIFEST_VERSION = "lexigaze-tpq-admission-draft-v1"
RECORD_VERSION = "lexigaze-reading-record-v1"
MAX_JSON_BYTES = 256 * 1024
CONTENT_GROUPS = {"item_id", "form_group", "article_group", "sense_family", "context_sha256"}
QUERY_KEYS = CONTENT_GROUPS | {"reader_id", "session_id", "block_index"}
TEXT_PAYLOAD = {"context", "target_start", "target_end"}
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")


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


def _input_time(part, label):
    available = _time(part["available_at"], f"{label}.available_at")
    sequence = _integer(part["event_sequence"], f"{label}.event_sequence")
    return available, sequence


def _check_query(query, label):
    for field in QUERY_KEYS - {"block_index", "context_sha256"}:
        _identifier(query[field], f"{label}.{field}")
    _hash(query["context_sha256"], f"{label}.context_sha256")
    _integer(query["block_index"], f"{label}.block_index", 1)


def _history_candidate(item, query, cutoff, snapshot):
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
    available, sequence = _input_time(item, "history")
    locked = _time(item["answer_locked_at"], "history.answer_locked_at")
    if locked > cutoff or available > cutoff or sequence >= snapshot:
        return "POST_CUTOFF_HISTORY"
    if locked > available:
        return "HISTORY_TIME_ORDER_INVALID"
    if any(item[key] == query[key] for key in CONTENT_GROUPS):
        return "SUPPORT_QUERY_FAMILY_OVERLAP"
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
    _object(
        gaze,
        set(binding) | {"capture_id", "observed_started_at", "observed_ended_at", "available_at", "event_sequence",
                        "provenance", "authorized", "clock_binding", "layout_binding", "gate_version",
                        "gate_basis", "gate_status", "values"},
        "gaze",
    )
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

    if window is None:
        return "READING_WINDOW_UNKNOWN"
    if any(gaze[key] != value for key, value in binding.items()):
        return "GAZE_BINDING_MISMATCH"
    if query["block_index"] != 1:
        return "LATER_BLOCK_GAZE"
    if gaze["provenance"] != "controlled_verified":
        return "GAZE_PROVENANCE_UNKNOWN"
    if not gaze["authorized"]:
        return "UNAUTHORIZED_GAZE"
    if gaze["clock_binding"] != "verified":
        return "CLOCK_BINDING_UNKNOWN"
    if gaze["layout_binding"] != "verified":
        return "LAYOUT_BINDING_UNKNOWN"
    if any(gaze[field] is None for field in ("observed_started_at", "observed_ended_at", "available_at", "event_sequence")):
        return "GAZE_TIMING_UNKNOWN"
    start = _time(gaze["observed_started_at"], "gaze.observed_started_at")
    end = _time(gaze["observed_ended_at"], "gaze.observed_ended_at")
    available, sequence = _input_time(gaze, "gaze")
    reading_start = _time(window["started_at"], "reading_window.started_at")
    reading_end = _time(window["ended_at"], "reading_window.ended_at")
    if reading_end > cutoff or end > cutoff or available > cutoff or sequence >= snapshot:
        return "AFTER_GLOBAL_CUTOFF"
    if not reading_start <= start <= end <= reading_end or end > available:
        return "OUTSIDE_READING_WINDOW"
    if not boundary["gaze_gate_version"] or gaze["gate_version"] != boundary["gaze_gate_version"]:
        return "QUALITY_GATE_VERSION_MISMATCH"
    if gaze["gate_basis"] != "independent_sensing_error":
        return "QUALITY_GATE_NOT_INDEPENDENT"
    if gaze["gate_status"] == "fail":
        return "QUALITY_FAIL"
    if gaze["gate_status"] != "pass":
        return "QUALITY_UNKNOWN"
    return "ADMITTED"


def prediction_inputs(manifest):
    """Project only allowlisted model inputs. Fallback reuses the baseline arm and input."""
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

    history = manifest["history"]
    _need(isinstance(history, list), "history must be a list")
    accepted = {}
    seen = set()
    history_reasons = []
    for item in history:
        reason = _history_candidate(item, query, cutoff, snapshot)
        record_id = item["record_id"]
        _need(record_id not in seen, "duplicate history record")
        seen.add(record_id)
        history_reasons.append(reason)
        if reason == "ADMITTED":
            bucket = accepted.setdefault(item["source"], {"correct": 0, "answered": 0})
            bucket["correct"] += item["correct"]
            bucket["answered"] += item["answered"]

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
        "history_reasons": history_reasons or ["NO_PERSONAL_SUPPORT"],
        "gaze_reason": gaze_reason,
    }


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
    args = parser.parse_args(argv)
    try:
        if args.manifest:
            result = prediction_inputs(_read_json(args.manifest))
            del result["model_inputs"]
            result["audit_scope"] = "software_only_declared_lineage_and_routing"
            result["provenance_verified_by_checker"] = False
        else:
            result = audit_portable_record(_read_json(args.portable_record))
    except AdmissionError as exc:
        parser.exit(2, f"Rejected: {exc}\n")
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "Rejected: failed to read valid UTF-8 JSON\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
