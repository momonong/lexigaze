"""Replay the cutoff policies using the original workspace and synthetic evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "verify_prediction_schema.py"
SOURCE_COMMIT = "e3e84861908af61a6772b119dd6757a34d8b16b6"
FROZEN_COMMIT = "70a4102f18b643ae75763aeafcb9cc2b95e48297"
FROZEN_VERIFIER = Path("output/overnight-20261203/verify_prediction_schema_v1.py")
FROZEN_VERIFIER_SHA256 = "b9f03f921c7c597c370ac8f48b28d68afd476ff9b90f39d7a92b5a51af4c1eac"
SOURCE_FILES = {
    "core/learner_workspace.py": "33a7ad718d78d8ccd279ad21b9b02cebd164bac7",
    "core/objective_profile_walkthrough.py": "5ab75a93db80fc4bc79c855a9679fd798299ba00",
    "core/objective_profile_walkthrough_v1.json": "e0e34cd03f395433b84d9e4cc5bb36930281b8e5",
}
EPOCH = datetime(2026, 12, 3, tzinfo=timezone.utc)
IDENTITY = {"reader_id": "synthetic-reader", "session_id": "synthetic-workspace-1"}
GATE_VERSION = "synthetic-independent-gate-v1"
GROUPS = ("item_id", "form_group", "article_group", "sense_family")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def drive_source():
    """Run in a temporary directory containing the three unchanged source blobs."""
    from core.learner_workspace import LearnerWorkspaceStore
    from core.objective_profile_walkthrough import load_walkthrough_bank

    now = EPOCH
    bank = load_walkthrough_bank()
    items = {item["item_id"]: item for item in bank["items"]}
    store = LearnerWorkspaceStore(bank=bank, clock=lambda: now.timestamp())
    created = store.create()
    state, token = created["state"], created["session_id"]
    revealed = {}
    while state["phase"] != "completed":
        now += timedelta(seconds=1)
        request = {"revision": state["revision"]}
        phase = state["phase"]
        if phase == "reading":
            request["action"] = "complete_reading"
        elif phase == "answering":
            item = items[state["question"]["item_id"]]
            role = "idk" if not state["progress"]["answered"] else "correct"
            request.update(action="answer", option_id=next(
                option["option_id"] for option in item["options"] if option["role"] == role
            ))
        else:
            request.update(action=phase, value=None)
        state = store.advance(token, request)
        if state["phase"] == "answering":
            revealed[state["question"]["item_id"]] = now.isoformat(timespec="milliseconds")
    if len(revealed) != 10:
        raise RuntimeError("synthetic workspace did not reveal ten items")
    print(json.dumps({"record": state["record"], "revealed": revealed}))


def source_replay(temp):
    for name, digest in SOURCE_FILES.items():
        local = ROOT / name
        content = local.read_bytes().replace(b"\r\n", b"\n") if local.is_file() else b""
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != digest:
            content = subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob", digest])
            if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != digest:
                raise RuntimeError("fixed workspace source does not match its recorded blob")
        path = temp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    replay = subprocess.check_output(
        [sys.executable, "-X", "utf8", "-B", "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['drive_source']()", str(Path(__file__).resolve())],
        cwd=temp,
    )
    return json.loads(replay)


def event(timestamp, tie_order):
    elapsed = int((datetime.fromisoformat(timestamp) - EPOCH).total_seconds())
    return {"at": timestamp, "event_sequence": (elapsed + 1) * 10 + tie_order}


def availability(scheduled_event):
    return {"available_at": scheduled_event["at"], "event_sequence": scheduled_event["event_sequence"]}


def build_schedule(replay):
    # Negative evidence is verified separately against the unmodified export.
    # This fixture uses known simulated store transitions to create a schedule;
    # its sequence/freeze stamps, layout IDs and gaze are test-only additions.
    record, revealed = replay["record"], replay["revealed"]
    observations = record["profile"]["observations"]
    blocks, texts, gazes = [], [], []
    for row in record["measurement"]["reading_blocks"]:
        index, context = row["block_index"], row["context_text"]
        binding = {"block_index": index, "context_sha256": row["content_sha256"]}
        layout = f"synthetic-layout-{index}"
        opened, completed = event(row["started_at"], 0), event(row["cutoff_at"], 1)
        freeze = event(row["cutoff_at"], 4)
        targets = []
        for observation in (item for item in observations if item["block_index"] == index):
            item_id, word = observation["item_id"], observation["target"]
            start, end = None, None
            if word is not None:
                spans = list(re.finditer(rf"\b{re.escape(word)}\b", context, flags=re.IGNORECASE))
                if len(spans) != 1:
                    raise RuntimeError("word target must have a unique span in its source block")
                start, end = spans[0].span()
            target = {
                "item_id": item_id, "form_group": f"synthetic-form-{item_id}",
                "article_group": f"synthetic-block-{index}", "sense_family": word or f"passage-{index}",
                "target_start": start, "target_end": end, "revealed": event(revealed[item_id], 5),
                "answer_locked": event(observation["answer_locked_at"], 6),
            }
            targets.append(target)
            if word is not None:
                start_time = datetime.fromisoformat(opened["at"])
                gazes.append({
                    **IDENTITY, **binding, "item_id": item_id, "layout_id": layout,
                    "target_start": start, "target_end": end, "capture_id": f"synthetic-gaze-{item_id}",
                    "observed_started_at": (start_time + timedelta(milliseconds=200)).isoformat(),
                    "observed_ended_at": (start_time + timedelta(milliseconds=800)).isoformat(),
                    **availability(event(completed["at"], 3)), "provenance": "controlled_verified",
                    "authorized": True, "clock_binding": "verified", "layout_binding": "verified",
                    "gate_version": GATE_VERSION, "gate_basis": "independent_sensing_error",
                    "gate_status": "pass", "values": {"dwell_ms": 125.0, "fixation_count": 1},
                })
        blocks.append({**binding, "layout_id": layout, "opened": opened, "completed": completed,
                       "freeze": freeze, "targets": targets})
        texts.append({**IDENTITY, **binding, "context": context, **availability(opened)})
    schedule = {**IDENTITY, "provenance": "controlled_verified", "gaze_gate_version": GATE_VERSION, "blocks": blocks}
    return schedule, texts, gazes


def history():
    return [{
        "reader_id": IDENTITY["reader_id"], "session_id": "synthetic-independent-earlier-session",
        "item_id": "synthetic-independent-item", "form_group": "synthetic-independent-form",
        "article_group": "synthetic-independent-article", "sense_family": "synthetic-independent-sense",
        "context_sha256": hashlib.sha256(b"Independent synthetic support text.").hexdigest(),
        "block_index": 1, "record_id": "synthetic-independent-record", "source": "independent_anchor",
        "provenance": "controlled_verified", "authorized": True,
        "answer_locked_at": "2026-12-02T00:00:00Z", "available_at": "2026-12-02T00:00:01Z",
        "event_sequence": 0, "answered": 1, "correct": 1,
    }]


def manifest_for(schedule, texts, gazes, block, target):
    index = block["block_index"]
    query = {**IDENTITY, "block_index": index, "context_sha256": block["context_sha256"],
             **{key: target[key] for key in GROUPS}}
    return {
        "schema_version": "lexigaze-tpq-admission-sequential-v2",
        "query": query, "schedule": schedule, "texts": texts, "history": history(),
        "gazes": [gaze for gaze in gazes if gaze["block_index"] != index or gaze["item_id"] == target["item_id"]],
    }


def old_manifest(sequential, block, target, *, static_text):
    schedule = sequential["schedule"]
    first = schedule["blocks"][0]
    cutoff = first["freeze"]
    source = sequential["texts"][block["block_index"] - 1]
    text = {key: source[key] for key in ("context", "available_at", "event_sequence")}
    if static_text:
        text.update(available_at="2026-12-02T00:00:02Z", event_sequence=1)
    text.update(target_start=target["target_start"], target_end=target["target_end"])
    gaze = next((row for row in sequential["gazes"] if row["item_id"] == target["item_id"]), None)
    return {
        "schema_version": "lexigaze-tpq-admission-draft-v1",
        "query": sequential["query"],
        "boundary": {
            "first_question_cutoff_at": cutoff["at"], "snapshot_sequence": cutoff["event_sequence"],
            "first_question_release_sequence": first["targets"][0]["revealed"]["event_sequence"],
            "gaze_gate_version": GATE_VERSION,
        },
        "text": text,
        "reading_window": {"layout_id": block["layout_id"], "started_at": block["opened"]["at"],
                           "ended_at": block["completed"]["at"]},
        "history": sequential["history"],
        "gaze": {key: value for key, value in gaze.items() if key != "reader_id"} if gaze else None,
    }


def cli(value, *, checker=CHECKER, option="--manifest", schedule_pin=None):
    command = [sys.executable, "-X", "utf8", "-B", str(checker), option, "-"]
    if schedule_pin is not None:
        command.extend(("--schedule-sha256", schedule_pin))
    process = subprocess.run(command, input=encode(value), capture_output=True, check=False)
    if process.returncode == 0:
        return {"exit_code": 0, **json.loads(process.stdout)}
    if process.returncode != 2:
        raise RuntimeError(f"unexpected verifier process exit {process.returncode}")
    return {"exit_code": 2, "error": process.stderr.decode("utf-8").strip()}


def counts(rows):
    routes = Counter(row["effective_arms"]["Q"] for row in rows if row["exit_code"] == 0)
    gaze_reasons = Counter()
    for row in rows:
        if "gaze_reasons" in row:
            gaze_reasons.update(row["gaze_reasons"])
        elif "gaze_reason" in row:
            gaze_reasons.update([row["gaze_reason"]])
    return {"planned_targets": len(rows), "baseline_rejected": sum(row["exit_code"] != 0 for row in rows),
            "q_uses_gaze": routes["Q"], "q_falls_back_to_p": routes["P"], "q_falls_back_to_t": routes["T"],
            "text_candidate_reasons": dict(Counter(reason for row in rows for reason in row.get("text_reasons", []))),
            "gaze_candidate_reasons": dict(gaze_reasons)}


def negative_cases(example, pin):
    if __package__:
        from .verify_prediction_schema import prediction_inputs
    else:
        from verify_prediction_schema import prediction_inputs

    trials = {}
    target = example["query"]
    for name, field, value in (
        ("boundary_sequence_equal", "event_sequence", example["schedule"]["blocks"][1]["freeze"]["event_sequence"]),
        ("after_answer_acquisition", "observed_ended_at",
         example["schedule"]["blocks"][1]["targets"][1]["answer_locked"]["at"]),
        ("unverified_gaze", "clock_binding", "unknown"),
        ("unknown_capture_time", "observed_ended_at", None),
        ("different_reader", "reader_id", "different-synthetic-reader"),
    ):
        gaze = next(row for row in example["gazes"] if row["item_id"] == target["item_id"])
        trials[name] = cli({**example, "gazes": [{**gaze, field: value}]}, schedule_pin=pin)
    reordered = deepcopy(example)
    reordered["schedule"]["blocks"].reverse()
    trials["tampered_schedule"] = cli(reordered, schedule_pin=pin)
    trials["no_independent_schedule_pin"] = cli(example)
    kept = {**example, "texts": [row for row in example["texts"] if row["block_index"] <= target["block_index"]],
            "gazes": [row for row in example["gazes"] if row["block_index"] <= target["block_index"]]}
    trials["same_example_future_removed"] = cli(kept, schedule_pin=pin)
    backdated = deepcopy(example)
    for text in backdated["texts"]:
        if text["block_index"] > target["block_index"]:
            text.update(availability(example["schedule"]["blocks"][0]["opened"]))
    for gaze in backdated["gazes"]:
        if gaze["block_index"] > target["block_index"]:
            gaze.update({key: example["gazes"][0][key] for key in (
                "observed_started_at", "observed_ended_at", "available_at", "event_sequence",
            )})
    trials["future_sources_with_backdated_timestamps"] = cli(backdated, schedule_pin=pin)
    prefix = deepcopy(example)
    for block in prefix["schedule"]["blocks"][target["block_index"] - 1:]:
        if block["block_index"] > target["block_index"]:
            block.update(opened=None, completed=None, freeze=None)
        for item in block["targets"]:
            item.update(revealed=None, answer_locked=None)
    prefix_pin = hashlib.sha256(encode(prefix["schedule"])).hexdigest()
    trials["pre_reveal_prefix_for_same_second_question"] = cli(prefix, schedule_pin=prefix_pin)
    trials["completed_schedule_for_same_second_question"] = cli(example, schedule_pin=pin)
    if (trials["pre_reveal_prefix_for_same_second_question"]
            != trials["completed_schedule_for_same_second_question"]):
        raise RuntimeError("pre-reveal and completed schedule route the same history differently")
    completed = prediction_inputs(example, schedule_sha256=pin)
    trials["untampered_pre_reveal_projection_matches_completed"] = (
        prediction_inputs(prefix, schedule_sha256=prefix_pin) == completed
    )
    without_future = prediction_inputs(kept, schedule_sha256=pin)
    backdated_future = prediction_inputs(backdated, schedule_sha256=pin)
    trials["future_candidates_leave_all_model_inputs_and_routes_unchanged"] = all(
        without_future[key] == completed[key] == backdated_future[key]
        for key in ("model_inputs", "effective_arms")
    )
    if not (trials["untampered_pre_reveal_projection_matches_completed"]
            and trials["future_candidates_leave_all_model_inputs_and_routes_unchanged"]):
        raise RuntimeError("schedule prefix or future candidates changed the model inputs")
    prefix["schedule"]["blocks"][target["block_index"] - 1]["freeze"] = None
    trials["unfrozen_current_block"] = cli(
        prefix, schedule_pin=hashlib.sha256(encode(prefix["schedule"])).hexdigest()
    )
    return trials


def replay_receipt(temp, output):
    replay = source_replay(temp)
    record = replay["record"]
    frozen = temp / "frozen_v1_verifier.py"
    verifier_bytes = (ROOT / FROZEN_VERIFIER).read_bytes()
    if hashlib.sha256(verifier_bytes).hexdigest() != FROZEN_VERIFIER_SHA256:
        raise RuntimeError("archived v1 verifier does not match the original research version")
    frozen.write_bytes(verifier_bytes)
    audit = cli(record, option="--portable-record")
    schedule, texts, gazes = build_schedule(replay)
    pin = hashlib.sha256(encode(schedule)).hexdigest()
    rows = {"v1_actual_text_availability": [], "v1_pre_staged_static_text": [],
            "v2_no_gaze": [], "v2_synthetic_gaze_fixture": []}
    legacy_matched = 0
    for block in schedule["blocks"]:
        for position, target in enumerate(block["targets"], 1):
            manifest = manifest_for(schedule, texts, gazes, block, target)
            for mode, static in (("v1_actual_text_availability", False), ("v1_pre_staged_static_text", True)):
                draft = old_manifest(manifest, block, target, static_text=static)
                result = cli(draft)
                if result != cli(draft, checker=frozen):
                    raise RuntimeError("current v1 CLI disagrees with the frozen checker")
                legacy_matched += 1
                rows[mode].append({"target_block": block["block_index"], **result})
            no_gaze = cli({**manifest, "gazes": []}, schedule_pin=pin)
            result = cli(manifest, schedule_pin=pin)
            rows["v2_no_gaze"].append({"target_block": block["block_index"], **no_gaze})
            rows["v2_synthetic_gaze_fixture"].append({"target_block": block["block_index"], **result})
            if block["block_index"] == 2 and position == 2:
                example = manifest
    if audit.get("research_use_admission") != "reject" or cli(record)["exit_code"] != 2:
        raise RuntimeError("portable export lost the unauthenticated audit-only boundary")
    spot_checks = negative_cases(example, pin)
    output.joinpath("sequential-synthetic-manifest.json").write_bytes(encode(example) + b"\n")
    output.joinpath("trusted-synthetic-schedule.sha256").write_bytes((pin + "\n").encode("ascii"))
    return {
        "evidence_scope": "software_only_synthetic_timing_support_and_gaze",
        "python_version": sys.version.split()[0],
        "workspace_source_commit": SOURCE_COMMIT, "workspace_source_blobs": SOURCE_FILES,
        "portable_record_audit": audit, "portable_record_manifest_exit_code": 2,
        "frozen_verifier_commit": FROZEN_COMMIT, "frozen_verifier_path": FROZEN_VERIFIER.as_posix(),
        "frozen_verifier_sha256": FROZEN_VERIFIER_SHA256, "v1_cases_matching_frozen_checker": legacy_matched,
        "synthetic_schedule_sha256": pin,
        "routes": {key: counts(value) for key, value in rows.items()}, "per_target_routes": rows,
        "sequential_cli_spot_checks": spot_checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output" / "afternoon-20261203" / "time-horizon",
    )
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        result = replay_receipt(Path(temporary), output)
    receipt = output / "time-horizon-receipt.json"
    receipt.write_bytes((json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    print(receipt)
    print(json.dumps(result["routes"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
