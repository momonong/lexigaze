"""Verify published Ridge results are unchanged after checkpoint save and reload."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

from prepare_text_ablation_5090 import atomic_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint-save", type=Path, required=True)
    parser.add_argument("--checkpoint-replay", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    directories = [args.baseline, args.checkpoint_save, args.checkpoint_replay]
    summaries = [json.loads((directory / "text_ablation_summary.json").read_text(encoding="utf-8")) for directory in directories]
    baseline, saved, replayed = summaries
    if not baseline["metrics"] == saved["metrics"] == replayed["metrics"]:
        raise AssertionError("reported metrics or interval changed")
    same_files = {}
    for filename in ["text_ablation_metrics.csv", "text_ablation_folds.csv", "onestop_oof.csv.gz", "geco_l2_oof.csv.gz"]:
        hashes = {sha256(directory / filename) for directory in directories}
        if len(hashes) != 1:
            raise AssertionError(f"{filename} changed across Ridge runs")
        same_files[filename] = hashes.pop()
    checkpoints_verified = 0
    details = {}
    for slug in ("onestop", "geco_l2"):
        details[slug] = {}
        for precision in ("bf16", "fp32"):
            first = saved["corpora"][slug]["ridge_checkpoints"][precision]
            second = replayed["corpora"][slug]["ridge_checkpoints"][precision]
            if (first["saved"], first["reused"], second["saved"], second["reused"]) != (25, 0, 0, 25):
                raise AssertionError(f"unexpected checkpoint counts for {slug}/{precision}")
            if first["config_sha256"] != second["config_sha256"] or first["cells"] != second["cells"]:
                raise AssertionError(f"checkpoint identity/hash changed for {slug}/{precision}")
            checkpoint_dir = Path(first["directory"])
            if len(first["cells"]) != 25 or sha256(checkpoint_dir / "identity.json") != first["config_sha256"]:
                raise AssertionError(f"checkpoint manifest mismatch for {slug}/{precision}")
            for filename, cell in first["cells"].items():
                if sha256(checkpoint_dir / filename) != cell["checkpoint_sha256"]:
                    raise AssertionError(f"changed checkpoint bytes for {slug}/{precision}/{filename}")
            checkpoints_verified += len(first["cells"])
            details[slug][precision] = {"saved": first["saved"], "reused": second["reused"], "directory": str(checkpoint_dir)}
    receipt = {"status": "PASS", "utc_verified": datetime.now(UTC).isoformat(), "checkpoint_cells": checkpoints_verified,
               "models_per_cell": 4, "exact_same_sha256": same_files, "sources": list(map(str, directories)),
               "saved_run": {"utc_started": saved["utc_started"], "utc_completed": saved["utc_completed"], "wall_seconds": saved["wall_seconds"]},
               "replayed_run": {"utc_started": replayed["utc_started"], "utc_completed": replayed["utc_completed"], "wall_seconds": replayed["wall_seconds"]},
               "cells_by_corpus_and_precision": details}
    atomic_json(args.receipt, receipt)
    print(f"PASS {checkpoints_verified} saved and reloaded cells, 4 A–D models per cell, byte-identical metrics, fold denominators and OOF predictions")


if __name__ == "__main__":
    main()
