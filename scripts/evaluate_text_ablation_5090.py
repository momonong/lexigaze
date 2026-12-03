"""Evaluate four nested text predictors on simultaneously unseen readers and texts."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from core.cognition import generalization
from core.cognition.generalization import StandardizedRidge, fit_standardized_ridge, predict_standardized_ridge, stable_group_folds
from prepare_text_ablation_5090 import KEYS, atomic_json, checked_hash, sha256
from scripts import run_provo_text_model_experiment
from scripts.run_provo_text_model_experiment import _lexical_features

SEED = 20261203
FOLDS = 5
ALPHA = 1.0
FEATURES = ["log_char_length", "zipf_frequency", "surprisal_nats", "entropy_nats"]
MODELS = ["A", "B", "C", "D"]
PREDICTIONS = [f"prediction_{name}" for name in MODELS]
CONTRASTS = [("B", "A"), ("C", "B"), ("D", "C")]
METRICS = ["spearman", "pearson"]


def load_scores(directory: Path, receipt: dict, slug: str) -> pd.DataFrame:
    details = receipt["corpora"][slug]
    path = directory / details["feature_file"]
    checked_hash(path, details["feature_sha256"])
    scores = pd.read_csv(path, dtype={"document": str})
    if len(scores) != details["items"] or scores.duplicated(KEYS).any():
        raise ValueError(f"{slug} feature unit coverage failed")
    return scores


def precision_comparison(fp32: pd.DataFrame, bf16: pd.DataFrame) -> dict:
    comparison = fp32.merge(bf16, on=KEYS, how="outer", validate="one_to_one", suffixes=("_fp32", "_bf16"), indicator=True)
    if not comparison["_merge"].eq("both").all() or not comparison["subtoken_count_fp32"].eq(comparison["subtoken_count_bf16"]).all():
        raise ValueError("BF16/FP32 display items or token alignment differ")
    result = {"positions": len(comparison)}
    for feature in ("surprisal_nats", "entropy_nats"):
        differences = comparison[f"{feature}_bf16"].to_numpy() - comparison[f"{feature}_fp32"].to_numpy()
        absolute = np.abs(differences)
        result[feature] = {"mean_signed_delta": float(differences.mean()), "mean_absolute_delta": float(absolute.mean()),
                           "p95_absolute_delta": float(np.quantile(absolute, 0.95)), "max_absolute_delta": float(absolute.max())}
    return result


def load_items(prepared_dir: Path, details: dict) -> pd.DataFrame:
    path = prepared_dir / details["items_file"]
    checked_hash(path, details["items_sha256"])
    items = pd.read_csv(path, keep_default_na=False, dtype={"document": str, "text": str, "word": str})
    if len(items) != details["counts"]["items"] or items.duplicated(KEYS).any():
        raise ValueError("prepared display item identity failed")
    unique = {word: _lexical_features(word, 0, 1) for word in items["word"].unique()}
    for name in FEATURES[:2]:
        items[name] = items["word"].map({word: features[name] for word, features in unique.items()})
    return items


def load_rows(prepared_dir: Path, details: dict) -> pd.DataFrame:
    path = prepared_dir / details["rows_file"]
    checked_hash(path, details["rows_sha256"])
    rows = pd.read_csv(path, dtype={"reader": str, "document": str, "text": str})
    if len(rows) != details["counts"]["rows"] or not rows["trt_ms"].gt(0).all():
        raise ValueError("prepared TRT denominators do not match receipt")
    return rows.assign(log_trt=np.log1p(rows["trt_ms"].to_numpy(dtype=float)))


def attach_scores(rows, items, scores) -> pd.DataFrame:
    features = items[[*KEYS, *FEATURES[:2]]].merge(scores, on=KEYS, how="outer", validate="one_to_one")
    frame = rows.merge(features, on=KEYS, how="left", validate="many_to_one")
    if not np.isfinite(features[FEATURES].to_numpy(float)).all() or not np.isfinite(frame[FEATURES].to_numpy(float)).all():
        raise ValueError("feature join is incomplete or non-finite")
    return frame


def assign_folds(frame: pd.DataFrame, slug: str, source: dict) -> pd.DataFrame:
    if slug == "geco_l2":
        source_path = Path(source["source"])
        checked_hash(source_path, source["csv_sha256"])
        # Read coverage only, including rows excluded from TRT scoring.
        identity = pd.read_csv(source_path, usecols=["PP_NR", "PART"], dtype=str, keep_default_na=False)
        coverage = identity.drop_duplicates().groupby("PP_NR")["PART"].agg(lambda values: tuple(sorted(values)))
        if set(coverage.index) != set(frame["reader"]):
            raise ValueError("GECO raw reader coverage and prepared readers disagree")
        reader = {}
        for _, group in coverage.groupby(coverage):
            offset = len(reader) % FOLDS
            assignments = stable_group_folds(group.index, FOLDS, seed=SEED)
            reader.update({key: (fold + offset) % FOLDS for key, fold in assignments.items()})
        order = sorted(frame["text"].unique(), key=lambda value: tuple(map(int, value.split(":"))))
        text = {identity: fold for fold, identities in enumerate(np.array_split(order, FOLDS)) for identity in identities}
    else:
        reader = stable_group_folds(frame["reader"], FOLDS, seed=SEED)
        text = stable_group_folds(frame["text"], FOLDS, seed=SEED + 1)
    return frame.assign(reader_fold=frame["reader"].map(reader), text_fold=frame["text"].map(text))


def checkpoint_config(directory: Path, identity: dict) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "identity.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Ridge checkpoint identity changed: {directory}")
    else:
        atomic_json(receipt, identity)
    return sha256(receipt)


def mask_hash(train: np.ndarray, test: np.ndarray, config_hash: str) -> str:
    digest = hashlib.sha256(f"{config_hash}:{len(train)}".encode("ascii"))
    digest.update(np.packbits(train).tobytes())
    digest.update(np.packbits(test).tobytes())
    return digest.hexdigest()


def serialized_parameters(models: list[StandardizedRidge]) -> dict[str, np.ndarray]:
    arrays = {"alpha": np.array(ALPHA, dtype=np.float64)}
    for name, model in zip(MODELS, models, strict=True):
        arrays[f"{name}_mean"] = model.mean
        arrays[f"{name}_scale"] = model.scale
        arrays[f"{name}_intercept"] = model.coefficients[:1]
        arrays[f"{name}_coefficients"] = model.coefficients[1:]
    return arrays


def parameter_hash(parameters: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key, array in sorted(parameters.items()):
        digest.update(f"{key}:{array.shape}:{array.dtype.str}|".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_fold_checkpoint(path: Path, identity: str) -> list[StandardizedRidge]:
    with np.load(path, allow_pickle=False) as checkpoint:
        if str(checkpoint["identity"]) != identity:
            raise ValueError(f"changed train/test masks in Ridge checkpoint: {path}")
        parameters = {key: checkpoint[key] for key in checkpoint.files if key not in {"identity", "parameter_sha256"}}
        if str(checkpoint["parameter_sha256"]) != parameter_hash(parameters) or float(parameters["alpha"]) != ALPHA:
            raise ValueError(f"Ridge checkpoint integrity or alpha mismatch: {path}")
    models = []
    for size, name in enumerate(MODELS, start=1):
        mean = parameters[f"{name}_mean"]
        scale = parameters[f"{name}_scale"]
        intercept = parameters[f"{name}_intercept"]
        coefs = parameters[f"{name}_coefficients"]
        if (mean.shape != (size,) or scale.shape != mean.shape or coefs.shape != mean.shape
                or intercept.shape != (1,) or not np.all(scale > 0)
                or not all(np.isfinite(values).all() for values in (mean, scale, intercept, coefs))):
            raise ValueError(f"invalid numerical Ridge parameters in checkpoint: {path} / {name}")
        models.append(StandardizedRidge(mean, scale, np.concatenate((intercept, coefs)), ALPHA))
    return models


def save_fold_checkpoint(path: Path, identity: str, models: list[StandardizedRidge]) -> None:
    parameters = serialized_parameters(models)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **parameters, identity=np.array(identity), parameter_sha256=np.array(parameter_hash(parameters)))
    temp.replace(path)


def cross_fit(frame: pd.DataFrame, corpus_label: str, *, checkpoints: Path | None = None,
              checkpoint_identity: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    predictions = np.full((len(frame), len(MODELS)), np.nan)
    assigned = np.zeros(len(frame), dtype=np.int8)
    r_fold = frame["reader_fold"].to_numpy()
    t_fold = frame["text_fold"].to_numpy()
    x = frame[FEATURES].to_numpy(float)
    y = frame["log_trt"].to_numpy(float)
    denominators = []
    checkpoint_report = {"saved": 0, "reused": 0, "cells": {}}
    if checkpoints is not None:
        if not checkpoint_identity:
            raise ValueError("missing Ridge checkpoint identity")
        config_hash = checkpoint_config(checkpoints, checkpoint_identity)
        checkpoint_report.update(config_sha256=config_hash, directory=str(checkpoints))
    for i in range(FOLDS):
        for j in range(FOLDS):
            seen_reader, seen_text = r_fold != i, t_fold != j
            train, test = seen_reader & seen_text, ~seen_reader & ~seen_text
            train_groups = frame.loc[train, ["reader", "text", "document"]]
            test_groups = frame.loc[test, ["reader", "text", "document"]]
            if train_groups.empty or test_groups.empty:
                raise ValueError(f"empty train/test for double holdout {(i, j)}")
            for axis in ("reader", "text", "document"):
                if not set(train_groups[axis]).isdisjoint(test_groups[axis]):
                    raise AssertionError(f"{corpus_label} fold {(i, j)} leaked {axis}")
            denominators.append({
                "corpus": corpus_label, "reader_fold": i, "text_fold": j,
                "train_rows": int(train.sum()), "test_rows": int(test.sum()),
                "excluded_one_axis_rows": int((train == test).sum()),
                "train_readers": train_groups["reader"].nunique(), "test_readers": test_groups["reader"].nunique(),
                "train_texts": train_groups["text"].nunique(), "test_texts": test_groups["text"].nunique(),
                "train_documents": train_groups["document"].nunique(), "test_documents": test_groups["document"].nunique(),
                "test_word_positions": len(frame.loc[test, KEYS].drop_duplicates()),
            })
            if checkpoints is not None:
                cell_path = checkpoints / f"reader-{i}-text-{j}.npz"
                cell_hash = mask_hash(train, test, config_hash)
            if checkpoints is not None and cell_path.exists():
                models = load_fold_checkpoint(cell_path, cell_hash)
                checkpoint_report["reused"] += 1
            else:
                train_y = y[train]
                models = [fit_standardized_ridge(x[train, :size], train_y, alpha=ALPHA)
                          for size in range(1, len(MODELS) + 1)]
                if checkpoints is not None:
                    save_fold_checkpoint(cell_path, cell_hash, models)
                    checkpoint_report["saved"] += 1
            if checkpoints is not None:
                checkpoint_report["cells"][cell_path.name] = {"checkpoint_sha256": sha256(cell_path), "mask_sha256": cell_hash}
            for index, model in enumerate(models):
                active = slice(0, index + 1)
                predictions[test, index] = predict_standardized_ridge(model, x[test, active])
            assigned[test] += 1
    if not (assigned == 1).all() or not np.isfinite(predictions).all():
        raise AssertionError(f"{corpus_label}: OOF did not cover each row exactly once")
    scored = frame.assign(**dict(zip(PREDICTIONS, predictions.T, strict=True)))
    for cell in denominators:
        test_rows = scored.loc[(r_fold == cell["reader_fold"]) & (t_fold == cell["text_fold"])]
        for weighting in ("reader", "text"):
            values, _ = cluster_scores(test_rows, weighting, min_clusters=1)
            cell[f"scorable_test_{weighting}_clusters"] = len(values["spearman"])
            if len(values["spearman"]) != len(values["pearson"]):
                raise ValueError("Spearman and Pearson disagreed on scorable clusters")
    return scored, pd.DataFrame(denominators), checkpoint_report


def correlation_vector(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (centered[:, 0] @ centered[:, 1:]) / (norms[0] * norms[1:])


def cluster_scores(predictions: pd.DataFrame, weighting: str, *, min_clusters: int = 2) -> tuple[dict[str, np.ndarray], dict]:
    group_frame = predictions
    if weighting == "text":
        # A repeated display position counts once, as in the prior corpus text macros.
        group_frame = predictions.groupby(["text", *KEYS], as_index=False)[["log_trt", *PREDICTIONS]].mean()
    values = {name: [] for name in METRICS}
    clusters = group_frame.groupby(weighting, sort=True)
    for _, rows in clusters:
        n = len(rows)
        if n < 3:
            continue
        vector = rows[["log_trt", *PREDICTIONS]].to_numpy(float)
        values["pearson"].append(correlation_vector(vector))
        values["spearman"].append(correlation_vector(rankdata(vector, axis=0)))
    correlations = {}
    for metric, entries in values.items():
        matrix = np.array(entries)
        common = np.isfinite(matrix).all(axis=1)
        correlations[metric] = matrix[common]
        if len(correlations[metric]) < min_clusters:
            raise ValueError(f"{weighting}/{metric} has too few common model clusters")
    return correlations, {"scored_units": len(group_frame), "observed_clusters": clusters.ngroups}


def paired_results(values: np.ndarray, samples: int, seed: int, corpus: str, weighting: str,
                   metric: str, row_count: int, diagnostics: dict) -> list[dict]:
    size = len(values)
    rng = np.random.default_rng(seed)
    # Draw cluster multiplicities once per repeat for all nested models and deltas.
    counts = rng.multinomial(size, np.full(size, 1.0 / size), size=samples)
    replicates = counts @ values / size
    estimates = values.mean(axis=0)
    fields = {"corpus": corpus, "weighting": weighting, "metric": metric, "n_clusters": size,
              "n_rows": row_count, "n_units": diagnostics["scored_units"], "n_bootstrap": samples,
              "n_excluded_clusters": diagnostics["observed_clusters"] - size}
    results = []
    for index, model in enumerate(MODELS):
        interval = np.quantile(replicates[:, index], [0.025, 0.975])
        results.append({**fields, "contrast": model, "estimate": float(estimates[index]),
                        "ci_low": float(interval[0]), "ci_high": float(interval[1])})
    for higher, lower in CONTRASTS:
        hi, lo = MODELS.index(higher), MODELS.index(lower)
        interval = np.quantile(replicates[:, hi] - replicates[:, lo], [0.025, 0.975])
        results.append({**fields, "contrast": f"{higher}-{lower}", "estimate": float(estimates[hi] - estimates[lo]),
                        "ci_low": float(interval[0]), "ci_high": float(interval[1])})
    return results


def save_predictions(predictions: pd.DataFrame, output: Path):
    columns = ["reader", "text", "document", "item", "reader_fold", "text_fold", "log_trt", *PREDICTIONS]
    predictions[columns].to_csv(output, index=False, compression={"method": "gzip", "mtime": 0})


def main() -> None:
    start = time.perf_counter()
    started_at = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--amp-dir", type=Path, required=True)
    parser.add_argument("--first-amp-dir", type=Path, required=True)
    parser.add_argument("--fp32-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-checkpoints-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "text_ablation_summary.json"
    if summary_path.exists():
        raise FileExistsError("text ablation receipt already exists; select a fresh output directory")
    if args.bootstrap_samples < 100:
        raise ValueError("bootstrap-samples must be at least 100")
    checkpoints_dir = args.fold_checkpoints_dir or args.output_dir / "fold_checkpoints"
    evaluator_hash = sha256(Path(__file__))
    prepared_path = args.prepared_dir / "prepared.json"
    amp_receipt_path = args.amp_dir / "gpu_extraction.json"
    first_amp_receipt_path = args.first_amp_dir / "gpu_extraction.json"
    fp32_receipt_path = args.fp32_dir / "gpu_extraction.json"
    prepared, amp_receipt, first_amp_receipt, fp32_receipt = [json.loads(path.read_text(encoding="utf-8")) for path in
                                                             [prepared_path, amp_receipt_path, first_amp_receipt_path, fp32_receipt_path]]
    if (amp_receipt["compute_precision"] != "bfloat16" or not amp_receipt["determinism"]["torch_deterministic_algorithms"]
            or amp_receipt["model"] != fp32_receipt["model"] or amp_receipt["model"] != first_amp_receipt["model"]):
        raise ValueError("expected deterministic BF16 and matching BF16/FP32 extraction model identities")
    metrics = []
    folds = []
    corpora = {}
    for corpus_index, (slug, details) in enumerate(prepared["corpora"].items()):
        print(f"[{details['name']}] n={details['counts']['rows']}: fitting 5×5 held-out folds", flush=True)
        corpus_start = time.perf_counter()
        items = load_items(args.prepared_dir, details)
        rows = assign_folds(load_rows(args.prepared_dir, details), slug, details["source"])
        amp = load_scores(args.amp_dir, amp_receipt, slug)
        fp32 = load_scores(args.fp32_dir, fp32_receipt, slug)
        precision = precision_comparison(fp32, amp)
        initial_bf16 = load_scores(args.first_amp_dir, first_amp_receipt, slug)
        deterministic_delta = precision_comparison(initial_bf16, amp)
        checkpoint_identity = {
            "version": 1, "corpus": slug, "seed": SEED, "folds": FOLDS, "alpha": ALPHA,
            "features": {model: FEATURES[:index + 1] for index, model in enumerate(MODELS)},
            "source": details["source"], "prepared_rows_sha256": details["rows_sha256"], "prepared_items_sha256": details["items_sha256"],
            "evaluator_sha256": evaluator_hash, "ridge_source_sha256": sha256(Path(generalization.__file__)),
            "lexical_source_sha256": sha256(Path(run_provo_text_model_experiment.__file__)),
            "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "wordfreq"]},
        }
        amp_predictions, denominators, amp_checkpoints = cross_fit(
            attach_scores(rows, items, amp), details["name"], checkpoints=checkpoints_dir / slug / "bf16",
            checkpoint_identity={**checkpoint_identity, "precision": "bf16", "feature_sha256": amp_receipt["corpora"][slug]["feature_sha256"]},
        )
        fp32_predictions, fp32_denominators, fp32_checkpoints = cross_fit(
            attach_scores(rows, items, fp32), details["name"], checkpoints=checkpoints_dir / slug / "fp32",
            checkpoint_identity={**checkpoint_identity, "precision": "fp32", "feature_sha256": fp32_receipt["corpora"][slug]["feature_sha256"]},
        )
        if not denominators.equals(fp32_denominators):
            raise AssertionError("precision comparison used different folds")
        folds.append(denominators)
        local_file = args.output_dir / f"{slug}_oof.csv.gz"
        save_predictions(amp_predictions, local_file)
        precision_impact = {}
        for axis_index, weighting in enumerate(("reader", "text")):
            amp_values, diagnostics = cluster_scores(amp_predictions, weighting)
            fp32_values, _ = cluster_scores(fp32_predictions, weighting)
            precision_impact[weighting] = {}
            for metric_index, name in enumerate(METRICS):
                seed = SEED + 1_000 * corpus_index + 100 * axis_index + metric_index
                results = paired_results(amp_values[name], args.bootstrap_samples, seed, details["name"],
                                         weighting, name, len(rows), diagnostics)
                metrics.extend(results)
                deltas = (amp_values[name] - fp32_values[name]).mean(axis=0)
                precision_impact[weighting][name] = {
                    **dict(zip(MODELS, map(float, deltas), strict=True)),
                    **{f"{hi}-{lo}": float(deltas[MODELS.index(hi)] - deltas[MODELS.index(lo)]) for hi, lo in CONTRASTS},
                }
        corpora[slug] = {"corpus": details["name"], "counts": details["counts"], "source": details["source"],
                         "fit_wall_seconds": time.perf_counter() - corpus_start,
                         "oof_file": local_file.name, "oof_sha256": sha256(local_file),
                         "ridge_checkpoints": {"bf16": amp_checkpoints, "fp32": fp32_checkpoints},
                         "bf16_minus_fp32_features": precision, "bf16_minus_fp32_macro_correlations": precision_impact,
                         "deterministic_minus_initial_bf16_features": deterministic_delta}
        print(f"[{details['name']}] paired evaluation completed in {corpora[slug]['fit_wall_seconds']:.2f}s", flush=True)
    metrics_path = args.output_dir / "text_ablation_metrics.csv"
    folds_path = args.output_dir / "text_ablation_folds.csv"
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    pd.concat(folds, ignore_index=True).to_csv(folds_path, index=False)
    summary = {
        "schema_version": 1, "endpoint": "positive total reading time log1p(ms)",
        "split": "5 reader folds × 5 text folds; test=held reader AND held text; train=other reader AND other text",
        "seed": SEED, "folds_each_axis": FOLDS, "alpha": ALPHA, "bootstrap_samples": args.bootstrap_samples,
        "interval": "percentile cluster bootstrap conditional on fixed OOF; paired draws across nested models",
        "models": {model: FEATURES[:index + 1] for index, model in enumerate(MODELS)},
        "metrics": metrics, "fold_metrics_file": folds_path.name, "fold_metrics_sha256": sha256(folds_path),
        "metrics_file": metrics_path.name, "metrics_sha256": sha256(metrics_path), "corpora": corpora,
        "commands": sys.argv, "evaluator_sha256": evaluator_hash,
        "amp_extraction": {"path": str(amp_receipt_path), "sha256": sha256(amp_receipt_path)},
        "first_amp_extraction": {"path": str(first_amp_receipt_path), "sha256": sha256(first_amp_receipt_path)},
        "fp32_extraction": {"path": str(fp32_receipt_path), "sha256": sha256(fp32_receipt_path)},
        "prepared_receipt_sha256": sha256(prepared_path),
        "utc_started": started_at, "utc_completed": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - start,
    }
    atomic_json(summary_path, summary)
    print(f"[evaluation complete] {summary['wall_seconds']:.2f}s → {summary_path}", flush=True)


if __name__ == "__main__":
    main()
