"""Prepare the Phase 3 texts and TRT samples using the frozen source adapters."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

KEYS = ["document", "item"]
EXPECTED = {
    "OneStop": (20_788, 173, 371_443, 180, 30),
    "GECO L2": (56_411, 588, 359_320, 19, 588),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_hash(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"source SHA-256 mismatch for {path.name}: {actual}")
    return actual


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare_onestop(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from scripts import run_onestop_text_model_confirmation as source_adapter
    from scripts.prepare_onestop_confirmation import EXPECTED_SHA256

    source = data_root / "onestop/raw/ia_Paragraph_ordinary.csv.zip"
    source_hash = checked_hash(source, EXPECTED_SHA256)
    extracted = source.with_suffix("")
    raw_hash = checked_hash(extracted, "7f6ddd9c9f0d2e94b179b33da7afa0f9d939ae8473d473f0c20721ecc609169b")
    with zipfile.ZipFile(source) as archive:
        members = [entry for entry in archive.infolist() if entry.filename == extracted.name]
        if len(members) != 1 or members[0].file_size != extracted.stat().st_size:
            raise ValueError("OneStop archive and extracted receipt disagree")
    columns = list(source_adapter.IDENTITY_COLUMNS) + ["IA_DWELL_TIME"]
    chunks = pd.read_csv(extracted, usecols=columns, dtype=str, keep_default_na=False,
                         chunksize=source_adapter.CHUNK_ROWS, low_memory=False)
    selected = pd.concat([chunk.loc[source_adapter._scope_mask(chunk)] for chunk in chunks], ignore_index=True)
    mapping, items, identity = source_adapter.prepare_identity(selected[list(source_adapter.IDENTITY_COLUMNS)])
    outcomes = selected.assign(
        Trial_ID=source_adapter._trial_id(selected),
        IA_ID=source_adapter._integer_column(selected, "IA_ID"),
        IA_LABEL=source_adapter._normalize_labels(selected["IA_LABEL"]),
    ).merge(mapping[["Trial_ID", "Article_ID", "Text_ID"]], on="Trial_ID", validate="many_to_one")
    rename = {"Text_ID": "document", "Article_ID": "text", "IA_ID": "item", "IA_LABEL": "word",
              "participant_id": "reader", "IA_DWELL_TIME": "trt_ms"}
    return items.rename(columns=rename), outcomes.rename(columns=rename), {
        "archive_sha256": source_hash, "csv_sha256": raw_hash, "identity_rows": identity["selected_identity_rows"],
        "display_items_sha256": identity["item_identity_sha256"], "source": str(source),
    }


def prepare_geco(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from scripts import run_geco_l2_text_model_experiment as source_adapter

    source = data_root / "geco/L2ReadingData.csv"
    source_hash = checked_hash(source, source_adapter.EXPECTED_GECO_L2_SHA256)
    raw = pd.read_csv(source, usecols=list(source_adapter.SOURCE_COLUMNS), dtype=str,
                      keep_default_na=False, low_memory=False)
    outcomes, items = source_adapter._prepare_geco_l2(raw)
    rename = {"Participant_ID": "reader", "Text_ID": "document", "IA_ID": "item", "IA_LABEL": "word",
              "WORD_TOTAL_READING_TIME": "trt_ms"}
    items = items.rename(columns=rename).assign(text=lambda frame: frame["document"])
    outcomes = outcomes.rename(columns=rename).assign(text=lambda frame: frame["document"])
    return items, outcomes, {"csv_sha256": source_hash, "identity_rows": len(raw), "source": str(source)}


def finalize(items: pd.DataFrame, outcomes: pd.DataFrame, corpus: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    items = items[["text", "document", "item", "word"]].sort_values(KEYS).reset_index(drop=True)
    if items.duplicated(KEYS).any():
        raise ValueError(f"{corpus}: duplicate display position")
    items["word_index"] = items.groupby("document", sort=False).cumcount()
    outcomes = outcomes[["reader", "text", "document", "item", "word", "trt_ms"]].merge(
        items, on=["text", "document", "item", "word"], how="left", validate="many_to_one",
    )
    if outcomes["word_index"].isna().any():
        raise ValueError(f"{corpus}: outcome is missing display position")
    outcomes["trt_ms"] = pd.to_numeric(outcomes["trt_ms"], errors="coerce")
    first = outcomes["word_index"].eq(0)
    positive = np.isfinite(outcomes["trt_ms"]) & outcomes["trt_ms"].gt(0)
    eligible = outcomes.loc[~first & positive, ["reader", "text", "document", "item", "trt_ms"]].copy()
    observed = (len(items), items["document"].nunique(), len(eligible),
                eligible["reader"].nunique(), eligible["text"].nunique())
    if observed != EXPECTED[corpus]:
        raise ValueError(f"{corpus}: observed design {observed} != frozen denominators {EXPECTED[corpus]}")
    counts = dict(zip(["items", "documents", "rows", "readers", "texts"], observed, strict=True))
    counts.update(excluded_first_words=int(first.sum()), excluded_nonpositive_or_missing=int((~first & ~positive).sum()))
    return items, eligible, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if (args.run_dir / "prepared.json").exists():
        raise FileExistsError("prepared.json exists; keep the source preparation immutable")
    start = time.perf_counter()
    receipt = {"corpora": {}}
    for display, slug, loader in [("OneStop", "onestop", prepare_onestop), ("GECO L2", "geco_l2", prepare_geco)]:
        items, rows, provenance = loader(args.data_root)
        items, rows, counts = finalize(items, rows, display)
        items_path = args.run_dir / f"{slug}_items.csv.gz"
        rows_path = args.run_dir / f"{slug}_rows.csv.gz"
        items.to_csv(items_path, index=False, compression={"method": "gzip", "mtime": 0})
        rows.to_csv(rows_path, index=False, compression={"method": "gzip", "mtime": 0})
        receipt["corpora"][slug] = {
            "name": display, "counts": counts, "source": provenance,
            "items_file": items_path.name, "items_sha256": sha256(items_path),
            "rows_file": rows_path.name, "rows_sha256": sha256(rows_path),
        }
        print(f"Prepared {display}: {counts}", flush=True)
    receipt["wall_seconds"] = time.perf_counter() - start
    atomic_json(args.run_dir / "prepared.json", receipt)


if __name__ == "__main__":
    main()
