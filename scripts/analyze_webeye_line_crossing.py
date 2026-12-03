"""Replay the frozen WebEye Transformer and aggregate validation line errors locally."""

from __future__ import annotations

import argparse
import math
import os
import platform
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from webeye_eval_20261203 import lexical_layouts, likelihood, predict, score, winning_label
from webeye_gpu_20261203 import (
    LEXICAL_HASH, PAYLOAD_HASHES, CausalTransformer, digest, enable_cuda, load_captures,
    load_layouts, log, make_batches, read, utc, write,
)


EXPECTED_PRIMARY = (32392, 29282, 8513, 20769, 14481)
EDGE_QUARTILE = 0.25
FIGURE_DPI = 320
PAIR_EXCLUSIONS = ("trial_boundary", "invalid_clock_or_gap", "unresolved_reference_position", "invalid_webcam")


@dataclass(frozen=True)
class LinePosition:
    line: int
    center_x: float
    left: float
    right: float

    def fraction(self, x):
        return (x - self.left) / (self.right - self.left)

    @property
    def stratum(self):
        fraction = self.fraction(self.center_x)
        if fraction <= EDGE_QUARTILE:
            return "start_quartile"
        if fraction >= 1 - EDGE_QUARTILE:
            return "end_quartile"
        return "middle_half"


def public_positions(public):
    result = {}
    for layout, table in public.items():
        by_line = defaultdict(list)
        by_occurrence = {}
        for occurrence in table.occurrences[1:]:
            ordinal, line = occurrence["ordinal"], occurrence["line"]
            box = occurrence["bbox"]
            if ((ordinal, line) in by_occurrence or not all(map(math.isfinite, box))
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError("Invalid or ambiguous public occurrence geometry")
            by_occurrence[ordinal, line] = box
            by_line[line].append(box)
        lines = sorted(by_line)
        center_y = [np.median([(box[1] + box[3]) / 2 for box in by_line[line]]) for line in lines]
        if lines != list(range(len(lines))) or not np.all(np.diff(center_y) > 0):
            raise ValueError("Public line indices must be contiguous from top to bottom")
        spans = {line: (min(box[0] for box in boxes), max(box[2] for box in boxes))
                 for line, boxes in by_line.items()}
        positions = {}
        for label, (ordinal, line, _) in table.label_locations.items():
            left, _, right, _ = by_occurrence[ordinal, line]
            positions[label] = LinePosition(line, (left + right) / 2, *spans[line])
        result[layout] = positions
    return result


def fraction(count, denominator):
    return count / denominator if denominator else None


def count_outcome(counts, correct, cross_line, line_resolved):
    counts["eligible"] += 1
    counts["word_failures"] += not correct
    counts["cross_line"] += cross_line
    counts["both_lines_resolved"] += line_resolved


def rates(counts, all_cross):
    eligible = counts["eligible"]
    return {**{key: counts[key] for key in ("eligible", "word_failures", "cross_line", "both_lines_resolved")},
            "strict_word_error_rate_among_eligible": fraction(counts["word_failures"], eligible),
            "cross_line_rate_among_eligible": fraction(counts["cross_line"], eligible),
            "cross_line_rate_among_rows_with_both_lines": fraction(counts["cross_line"], counts["both_lines_resolved"]),
            "share_of_all_cross_line_errors": fraction(counts["cross_line"], all_cross)}


def webcam_x(row):
    return round(row.sensor[0] * 1920, 6)


def pair_exclusion(previous, current, phase_before, phase_after, gap_ms):
    if previous is None or previous.trial != current.trial:
        return "trial_boundary"
    if current.reset or not 0 < current.time - previous.time <= gap_ms:
        return "invalid_clock_or_gap"
    if phase_before is None or phase_after is None:
        return "unresolved_reference_position"
    if not previous.valid or not current.valid:
        return "invalid_webcam"
    return None


def describe(values):
    quartiles = np.percentile(values, [25, 50, 75]).tolist() if values else (None, None, None)
    return dict(zip(("q25", "median", "q75"), quartiles, strict=True), n=len(values))


def horizontal_measurements(row, reference, predicted):
    result = {}
    if row.valid:
        x = webcam_x(row)
        result["webcam_x_minus_reference_center_px"] = x - reference.center_x
        result["webcam_x_as_fraction_of_reference_line"] = reference.fraction(x)
        result["webcam_minus_reference_center_over_reference_line_width"] = (
            reference.fraction(x) - reference.fraction(reference.center_x))
    if predicted is not None:
        result["predicted_center_minus_reference_center_px"] = predicted.center_x - reference.center_x
        result["predicted_center_as_fraction_of_predicted_line"] = predicted.fraction(predicted.center_x)
    return result


def analyze_rows(rows, predictions, positions, gap_ms):
    signed, edge_counts, pair_counts, exclusions = (defaultdict(Counter) for _ in range(4))
    horizontal = defaultdict(lambda: defaultdict(list))
    edge_swings = {"proxy_yes": [], "proxy_no": []}
    previous, previous_reference = None, None
    for row, predicted_label in zip(rows, predictions, strict=True):
        layout = positions[row.layout]
        reference, predicted = layout.get(row.label), layout.get(predicted_label)
        if row.label is not None:
            correct = row.label == predicted_label
            line_resolved = reference is not None and predicted is not None
            delta = predicted.line - reference.line if line_resolved else None
            cross_line = delta is not None and delta != 0
            outcome = (correct, cross_line, line_resolved)
            count_outcome(edge_counts[reference.stratum if reference else "unresolved"], *outcome)
            if line_resolved:
                if cross_line:
                    count_outcome(signed[delta], *outcome)
                    groups = ("cross_line", "above" if delta < 0 else "below", f"delta_{delta:+d}")
                else:
                    groups = ("correct" if correct else "same_line_strict_failure",)
                for metric, value in horizontal_measurements(row, reference, predicted).items():
                    for group in groups:
                        horizontal[group][metric].append(value)

            exclusion = pair_exclusion(previous, row, previous_reference, reference, gap_ms)
            if exclusion:
                count_outcome(exclusions[exclusion], *outcome)
            else:
                forward_one = reference.line - previous_reference.line == 1
                edge_transition = (forward_one and previous_reference.stratum == "end_quartile"
                                   and reference.stratum == "start_quartile")
                move_x = webcam_x(row) - webcam_x(previous)
                proxy = "proxy_yes" if edge_transition and move_x < 0 else "proxy_no"
                count_outcome(pair_counts["all_comparable_pairs", proxy], *outcome)
                if forward_one:
                    count_outcome(pair_counts["forward_one_reference_line_pairs", proxy], *outcome)
                if edge_transition:
                    count_outcome(pair_counts["forward_edge_to_edge_pairs", proxy], *outcome)
                    edge_swings[proxy].append(move_x)
        previous, previous_reference = row, reference

    signed_counts = {str(delta): signed[delta]["cross_line"] for delta in sorted(signed)}
    all_cross = sum(signed_counts.values())
    proxy_result = {scope: {proxy: rates(pair_counts[scope, proxy], all_cross)
                            for proxy in ("proxy_yes", "proxy_no")}
                    for scope in ("all_comparable_pairs", "forward_one_reference_line_pairs",
                                  "forward_edge_to_edge_pairs")}
    proxy_result["not_evaluable"] = {key: rates(exclusions[key], all_cross) for key in PAIR_EXCLUSIONS}
    proxy_result["edge_to_edge_webcam_dx_px"] = {key: describe(values) for key, values in edge_swings.items()}
    reference_rates = {key: rates(edge_counts[key], all_cross)
                       for key in ("start_quartile", "middle_half", "end_quartile", "unresolved")}
    reference_rates["unresolved"]["cross_line_rate_among_eligible"] = None
    return {
        "signed_cross_line_counts": signed_counts,
        "reference_line_position": reference_rates,
        "horizontal_offsets": {group: {key: describe(values) for key, values in metrics.items()}
                               for group, metrics in horizontal.items()},
        "return_sweep_proxy": proxy_result,
    }


def check_primary(primary, expected):
    for key in ("pooled", "per_reader", "macro_reader_accuracy", "error_type", "line_confusion",
                "event_confusion", "webcam_geometry_diagnostic", "transition_detection"):
        if primary[key] != expected[key]:
            raise ValueError(f"Replayed primary Transformer differs from archived {key}")
    pooled = primary["pooled"]
    counts = tuple(pooled[key] for key in ("requested", "eligible", "correct", "failed_eligible"))
    if (*counts, primary["error_type"]["cross_line"]) != EXPECTED_PRIMARY:
        raise ValueError("Primary result counts differ from locked validation totals")


def line_matrix_delta(matrix):
    counts = Counter()
    for reference, row in matrix.items():
        if not reference.startswith("line_"):
            continue
        for prediction, count in row.items():
            if prediction.startswith("line_") and prediction != reference:
                counts[int(prediction[5:]) - int(reference[5:])] += count
    return {str(delta): counts[delta] for delta in sorted(counts)}


def direction_summary(signed, pooled):
    groups = {"above_any": sum(value for key, value in signed.items() if int(key) < 0),
              "below_any": sum(value for key, value in signed.items() if int(key) > 0),
              "previous_line": signed.get("-1", 0), "next_line": signed.get("1", 0),
              "above_two_or_more": sum(value for key, value in signed.items() if int(key) <= -2),
              "below_two_or_more": sum(value for key, value in signed.items() if int(key) >= 2),
              "either_direction_two_or_more": sum(value for key, value in signed.items() if abs(int(key)) >= 2)}
    cross = sum(signed.values())
    denominators = {"requested": pooled["requested"], "eligible": pooled["eligible"],
                    "strict_word_failures": pooled["failed_eligible"], "cross_line": cross}
    return {"denominators": denominators,
            "groups": {key: {"count": value, **{f"fraction_of_{name}": fraction(value, n)
                       for name, n in denominators.items()}} for key, value in (groups | signed).items()}}


def replay(args):
    source = args.overnight / "webeye_evaluation.json"
    cuda_source = args.overnight / "cuda-decode-02" / "cuda_decode_parity.json"
    training_path = args.overnight / "training.json"
    train_config_path = args.overnight / "config-before-results.json"
    eval_config_path = args.overnight / "evaluation-config-before-results.json"
    original, archived_cuda, training = read(source), read(cuda_source), read(training_path)
    config, evaluation = read(train_config_path), read(eval_config_path)
    seed = original["primary_seed"]
    if (seed != 17 or seed != evaluation["primary_seed"] or seed != config["seeds"][0]
            or original["test_read"] or training["test_read"] or training["mode"] != "full"):
        raise ValueError("Unexpected seed, source split, or training mode")
    if training["config_sha256"] != original["training_config_sha256"]:
        raise ValueError("Archived evaluation and training disagree on the configuration")
    model_entry = next(run for run in training["runs"] if run["seed"] == seed)
    if args.checkpoint.name != model_entry["checkpoint"]:
        raise ValueError("Unexpected seed checkpoint basename")
    frozen_files = {
        "training_receipt": (training_path, original["training_receipt_sha256"]),
        "training_config": (train_config_path, training["config_sha256"]),
        "evaluation_config": (eval_config_path, original["evaluation_config_sha256"]),
        "encoder": (Path(__file__).with_name("webeye_gpu_20261203.py"), training["model_implementation_sha256"]),
        "evaluator": (Path(__file__).with_name("webeye_eval_20261203.py"), original["evaluation_implementation_sha256"]),
        "seed_17_checkpoint": (args.checkpoint, model_entry["checkpoint_sha256"]),
    }
    hashes = {"archived_evaluation": digest(source), "archived_cuda_recheck": digest(cuda_source),
              "analysis_script": digest(Path(__file__))}
    for key, (path, expected) in frozen_files.items():
        hashes[key] = digest(path)
        if hashes[key] != expected:
            raise ValueError(f"Frozen {key} hash mismatch")
    for rel in ("candidates.json", "validation/predictors.csv", "validation/reference.csv"):
        hashes[rel] = digest(args.payload / rel)
        if hashes[rel] != PAYLOAD_HASHES[rel] or hashes[rel] != original["read_sha256"][rel]:
            raise ValueError(f"Frozen {rel} hash mismatch")
    hashes["public_lexical_features"] = digest(args.lexical)
    if (hashes["public_lexical_features"] != LEXICAL_HASH
            or hashes["public_lexical_features"] != original["read_sha256"]["public_lexical_features"]):
        raise ValueError("Frozen public lexical lookup hash mismatch")
    cuda_source_keys = {"original_validation_receipt": "archived_evaluation", "model_checkpoint": "seed_17_checkpoint",
                        "training_config": "training_config", "evaluation_config": "evaluation_config",
                        "training_code": "encoder", "evaluation_code": "evaluator"}
    if (archived_cuda["seed"] != seed or archived_cuda["test_read"]
            or any(archived_cuda["source_sha256"][key] != hashes[value] for key, value in cuda_source_keys.items())):
        raise ValueError("Archived CUDA cross-check differs from the locked run")

    layouts = load_layouts(args.payload)
    public = lexical_layouts(args.lexical, layouts)
    rows = load_captures(args.payload, "validation", layouts, config["gap_reset_ms"])
    batches = make_batches(rows, layouts, config["window"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["seed"], checkpoint["epoch"], checkpoint["config_sha256"]) != (
            seed, config["epochs"], hashes["training_config"]):
        raise ValueError("Checkpoint metadata differs from locked seed, epoch, or configuration")
    device = enable_cuda()
    torch.manual_seed(seed)
    model = CausalTransformer(config["window"], config["hmm_sigma_px"], config["unknown_logit"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    logits, resources = predict(model, batches, evaluation, checkpoint, device, len(rows))
    del model
    torch.cuda.empty_cache()
    predictions = [winning_label(likelihood(logits[index, :len(layouts[row.layout].states)]),
                                 layouts[row.layout].label_to_states) if row.valid else None
                   for index, row in enumerate(rows)]
    primary = score(rows, predictions, layouts, public, evaluation)
    check_primary(primary, original["primary_results"]["transformer"])
    check_primary(primary, archived_cuda["cuda_metrics"]["transformer"])
    supplemental = analyze_rows(rows, predictions, public_positions(public), config["gap_reset_ms"])
    signed = supplemental["signed_cross_line_counts"]
    matrix = primary["line_confusion"]
    if signed != line_matrix_delta(matrix) or sum(signed.values()) != primary["error_type"]["cross_line"]:
        raise ValueError("Signed displacements disagree with the complete primary confusion matrix")
    pooled = primary["pooled"]
    edge = supplemental["reference_line_position"]
    proxy = supplemental["return_sweep_proxy"]
    ambiguous_reference = edge["unresolved"]["eligible"] - pooled["unsupported"]
    if ambiguous_reference < 0:
        raise ValueError("An unsupported reference unexpectedly has public geometry")
    for strata in (edge, proxy["all_comparable_pairs"] | proxy["not_evaluable"]):
        actual = tuple(sum(value[key] for value in strata.values())
                       for key in ("eligible", "word_failures", "cross_line"))
        if actual != (pooled["eligible"], pooled["failed_eligible"], sum(signed.values())):
            raise ValueError("Stratified opportunities do not recover the primary denominators")

    summary = {"schema": "webeye-validation-line-crossing-v1", "primary_seed": seed,
               "split": "validation", "pooled": pooled, "strict_word_error_types": primary["error_type"],
               "full_reference_by_predicted_line_matrix": matrix,
               "reference_geometry_exclusions": {"no_eligible_reference_label": pooled["missing_reference"],
                                                 "unsupported_reference_label": pooled["unsupported"],
                                                 "ambiguous_supported_reference_label": ambiguous_reference},
               "direction": direction_summary(signed, pooled), **supplemental,
               "definitions": {
                   "line_order": "Public bbox vertical order, 0-based raw and 1-based displayed from top to bottom.",
                   "signed_displacement": "Predicted public line rank minus reference public line rank.",
                   "reference_position": "Center of one public reference bbox relative to the leftmost and rightmost "
                                         "public word-box edges on that line. Start <= .25; end >= .75; middle otherwise.",
                   "horizontal_offsets": "Public screen px, positive rightwards. Fractions are unbounded relative "
                                         "to each named line's public word-box span. Center shifts use the reference "
                                         "center as zero. Reported only for rows with both public lines resolved; webcam "
                                         "metrics additionally require valid webcam observations.",
                   "return_sweep_proxy": f"Adjacent rows in the same trial, finite clock and 0 < gap <= {config['gap_reset_ms']} ms, "
                                         "both webcam observations and public reference locations valid. Proxy requires "
                                         "reference line +1, previous end quartile, current start quartile and negative "
                                         "current-minus-previous webcam x. Outcome is scored on the current row.",
                   "return_sweep_exclusion_precedence": PAIR_EXCLUSIONS,
               }}
    receipt = {"schema": "webeye-line-crossing-replay-v1", "seed": seed, "epoch": checkpoint["epoch"],
               "sha256": hashes, "role": "validation only", "train_rows_read": False, "test_read": False,
               "individual_identifiers_or_row_data_exported": False, "canonical_primary_metrics_exact": True,
               "archived_cuda_primary_metrics_exact": True,
               "replayed_primary_sections": list(primary), "matrix_cross_line_sum_checked": True,
               "edge_and_proxy_denominators_checked": True,
               "device": torch.cuda.get_device_name(device), "pytorch": torch.__version__,
               "cuda_runtime": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.system(), "inference": resources,
               "inference_precision": "CUDA BF16 autocast with frozen FP32 weights; original CPU alias decoder"}
    return summary, receipt


def plot(summary, path, cache_dir):
    os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import PercentFormatter

    navy, teal, ink = "#13456f", "#72b5ab", "#162838"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "hatch.linewidth": 0.6, "savefig.facecolor": "white"})
    fig, (bars, grid) = plt.subplots(1, 2, figsize=(11.8, 5.35), gridspec_kw={"width_ratios": [1, 1.24]})
    fig.subplots_adjust(left=.09, right=.936, bottom=.24, top=.78, wspace=.36)
    fig.text(.09, .935, "Cross-line errors in WebEye validation", fontsize=19, fontweight="bold")
    n = summary["direction"]["denominators"]
    fig.text(.09, .881, f"Causal Transformer · seed 17 · {n['cross_line']:,} cross-line errors / "
                         f"{n['strict_word_failures']:,} strict word failures / {n['eligible']:,} eligible rows",
             fontsize=10.5)

    signed = summary["signed_cross_line_counts"]
    deltas, counts = zip(*((int(key), value) for key, value in signed.items()), strict=True)
    percentages = np.asarray(counts) / n["cross_line"]
    bar_x = np.arange(len(deltas))
    for x, delta, count, ratio in zip(bar_x, deltas, counts, percentages, strict=True):
        bars.bar(x, ratio, color=navy if delta < 0 else teal, edgecolor=ink,
                 width=.65, hatch="///" if delta < 0 else None, linewidth=.55)
        bars.text(x, ratio + .012, f"{count:,}\n{ratio:.2%}", ha="center", va="bottom", fontsize=8)
    bars.set(ylim=(0, .82), yticks=[0, .2, .4, .6, .8],
             xticks=bar_x, xticklabels=[f"{delta:+d}".replace("-", "−") for delta in deltas],
             xlabel="Predicted line minus reference line", ylabel="Share of cross-line errors")
    bars.set_title("A   Signed line displacement", loc="left", fontsize=11, fontweight="bold", pad=10)
    bars.yaxis.set_major_formatter(PercentFormatter(1))
    bars.grid(axis="y", alpha=.22, linewidth=.65)
    bars.set_axisbelow(True)
    for side in ("top", "right"):
        bars.spines[side].set_visible(False)
    bars.legend(handles=[Patch(facecolor=navy, edgecolor=ink, hatch="///", label="Above reference"),
                         Patch(facecolor=teal, edgecolor=ink, label="Below reference")],
                loc="upper right", frameon=False, fontsize=8)

    matrix = summary["full_reference_by_predicted_line_matrix"]
    public_lines = sorted(key for key in matrix if key.startswith("line_"))
    columns = public_lines + ["abstain"]
    counts = np.array([[matrix[ref].get(pred, 0) for pred in columns] for ref in public_lines])
    totals = np.array([sum(matrix[ref].values()) for ref in public_lines])
    row_fraction = counts / totals[:, None]
    heatmap = grid.imshow(row_fraction, cmap="Blues", vmin=0, vmax=.75, aspect="auto")
    for y, x in np.ndindex(counts.shape):
        count, ratio = counts[y, x], row_fraction[y, x]
        star = "*" if 0 < count < 50 else ""
        grid.text(x, y, f"{count:,}{star}", ha="center", va="center", fontsize=9,
                  color="white" if ratio > .40 else ink, fontweight="bold" if x == y else "normal")
        if x == y:
            grid.add_patch(Rectangle((x - .49, y - .49), .98, .98, linewidth=1,
                                     edgecolor="white" if ratio > .40 else ink,
                                     facecolor="none", linestyle="--"))
    grid.set(xlabel="Predicted line",
             ylabel="Reference line (eligible n)", xticks=np.arange(len(columns)),
             xticklabels=[key[5:] for key in public_lines] + ["Abstain"],
             yticks=np.arange(len(public_lines)),
             yticklabels=[f"{key[5:]}  ({n:,})" for key, n in zip(public_lines, totals, strict=True)])
    grid.tick_params(length=0)
    grid.set_title("B   Reference × predicted line", loc="left", fontsize=11, fontweight="bold", pad=10)
    colorbar = fig.colorbar(heatmap, ax=grid, fraction=.052, pad=.025, ticks=[0, .25, .50, .75],
                           format=PercentFormatter(1))
    colorbar.set_label("Share of reference-line rows", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    omitted_reference = sum(matrix.get("unsupported_or_ambiguous", {}).values())
    fig.text(.09, .078, f"Panel B shows counts and row-normalized shading. Dashed cells mark same-line predictions, "
                         f"including wrong words. * 1–49 rows.\n"
                         f"Public lines run top to bottom. {omitted_reference:,} eligible rows have unresolved reference lines "
                         f"and {summary['pooled']['missing_reference']:,} requested rows lack a reference label.", fontsize=8)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--overnight", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    if args.figure.exists():
        parser.error("figure path already exists; choose a new replay destination")
    args.out.mkdir(parents=True, exist_ok=False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    started, clock = utc(), time.perf_counter()
    torch.set_num_threads(2)
    summary, receipt = replay(args)
    summary_path = args.out / "line_crossing_summary.json"
    write(summary_path, summary)
    with tempfile.TemporaryDirectory(dir=args.out) as cache:
        receipt["matplotlib"] = plot(summary, args.figure, Path(cache).resolve())
    receipt.update({"started_utc": started, "finished_utc": utc(), "wall_seconds": time.perf_counter() - clock,
                    "figure_dpi": FIGURE_DPI, "output_sha256": {
                        args.figure.name: digest(args.figure), summary_path.name: digest(summary_path)}})
    write(args.out / "line_crossing_replay.json", receipt)
    log("webeye_line_crossing_replayed", signed_cross_line_counts=summary["signed_cross_line_counts"],
        **summary["direction"]["denominators"])


if __name__ == "__main__":
    main()
