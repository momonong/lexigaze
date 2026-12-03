"""Evaluate frozen WebEye checkpoints and causal baselines using aggregate receipts."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.optimize import minimize
from scipy.special import log_ndtr

from webeye_gpu_20261203 import (
    LEXICAL_HASH, PAYLOAD_HASHES, CausalTransformer, digest, enable_cuda, load_captures,
    load_layouts, log, make_batches, read, utc, write,
)


@dataclass
class Occurrences:
    geometry: np.ndarray
    slots: np.ndarray
    zipf: np.ndarray
    occurrences: list
    label_locations: dict
    mixing: np.ndarray


def lexical_layouts(path, layouts):
    if digest(path) != LEXICAL_HASH:
        raise ValueError("Frozen public lexical source drift")
    source = read(path)
    by_layout = defaultdict(list)
    for item in source["occurrences"].values():
        by_layout[f"Freq_sentences:{item['item_id']}:{item['condition']}"].append(item)
    result = {}
    for key, layout in layouts.items():
        words = [None] + sorted(by_layout[key], key=lambda item: item["ordinal"])
        slot_by_id = {word["occurrence_id"]: i for i, word in enumerate(words) if word}
        aliases = source["state_to_occurrence"][key]
        slots = np.zeros(len(layout.states), dtype=np.int64)
        for i in range(1, len(layout.states)):
            candidate_slots = [slot_by_id[identity] for identity in aliases[str(i)]]
            if len(candidate_slots) != 1:
                raise ValueError("Candidate occurrence map is not unique")
            slots[i] = candidate_slots[0]
        frequency = np.asarray([np.nan if word is None or word["lexical_zipf"] is None or
                                word["lexical_source_conflict"] else word["lexical_zipf"]
                                for word in words], dtype=np.float64)
        label_locations = {}
        for label, indices in layout.label_to_states.items():
            values = {slots[i] for i in indices}
            if label is not None and len(values) == 1:
                word = words[next(iter(values))]
                label_locations[label] = (word["ordinal"], word["line"], label[0])
        geometry = np.zeros((len(words), 2), dtype=np.float64)
        for i, word in enumerate(words[1:], 1):
            x1, y1, x2, y2 = word["bbox"]
            geometry[i] = [(x1 + x2) / 2, (y1 + y2) / 2]
        mixing = (np.arange(len(words))[:, None] == slots[None, :]).astype(np.float64)
        counts = mixing.sum(axis=1)
        if not np.all(counts >= 1):
            raise ValueError("Public occurrence has no corresponding state")
        result[key] = Occurrences(geometry, slots, frequency, words, label_locations, mixing / counts[:, None])
    return result


def duration_intervals(rows, public):
    """Reference visits supply offline train targets only, excluding ambiguous and censored visits."""
    intervals = []
    active = []
    previous_key = None
    for row in rows:
        location = public[row.layout].label_locations.get(row.label)
        key = (row.layout, location[0]) if location is not None and math.isfinite(row.time) else None
        if row.reset or key is None:
            active = []
        elif key != previous_key and len(active) == 2:
            left, old = active
            lower, upper = old[2] - old[1], row.time - left[2]
            if upper > lower >= 0:
                intervals.append((lower, upper, public[old[0][0]].zipf[old[0][1]]))
        if key is not None:
            if active and active[-1][0] == key:
                active[-1][2] = row.time
            else:
                active = (active + [[key, row.time, row.time]])[-2:]
        previous_key = key
    return np.asarray(intervals, dtype=np.float64)


def duration_parameters(zipfs, coefficient, median_bounds):
    feature = np.where(np.isfinite(zipfs), zipfs - coefficient["zipf_center"], 0)
    mu = np.clip(coefficient["mu"] + coefficient["slope"] * feature, *np.log(median_bounds))
    return mu, coefficient["sigma"]


def log_survival(ages, mu, sigma):
    with np.errstate(divide="ignore"):
        log_age = np.log(ages)
    return log_ndtr((mu - log_age) / sigma)


def fit_duration(rows, public, config):
    samples = duration_intervals(rows, public)
    if len(samples) == 0:
        raise ValueError("No bounded train visits")
    lo, hi, zipfs = samples.T
    bounds = config["median_duration_bounds_ms"]
    center = config["zipf_center"]

    def objective(mu, sigma, slope):
        fitted_mu, fitted_sigma = duration_parameters(
            zipfs, {"mu": mu, "sigma": sigma, "slope": slope, "zipf_center": center}, bounds)
        start = log_survival(lo, fitted_mu, fitted_sigma)
        end = log_survival(hi, fitted_mu, fitted_sigma)
        return float(-np.mean(start + np.log(-np.expm1(np.minimum(end - start, -1e-15)))))

    shared_min = minimize(lambda values: objective(*values, 0), [math.log(150), .8],
                          method="L-BFGS-B", bounds=[tuple(np.log(bounds)), tuple(config["scale_bounds"])])
    if not shared_min.success:
        raise RuntimeError("Shared train-only duration fit did not converge")
    mu, sigma = map(float, shared_min.x)
    zipf_min = minimize(lambda values: objective(mu, sigma, values[0]), [0.],
                        method="L-BFGS-B", bounds=[tuple(config["slope_bounds_log_median_per_zipf"])])
    if not zipf_min.success:
        raise RuntimeError("Zipf train-only duration fit did not converge")
    slope = float(zipf_min.x[0])
    shared = {"mu": mu, "sigma": sigma, "slope": 0.0, "zipf_center": center}
    return {"shared": shared, "zipf": dict(shared, slope=slope), "bounded_visits": len(samples),
            "bounded_visits_with_public_zipf": int(np.isfinite(zipfs).sum()),
            "interval_nll_shared": float(shared_min.fun), "interval_nll_zipf": float(zipf_min.fun),
            "method": "bounded L-BFGS-B train-only interval likelihood; freeze shared intercept and scale before fitting Zipf slope",
            "split": "train", "source_public_zipf_sha256": LEXICAL_HASH}


def transitions(centers, scale, floor, exclude_stay=False):
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    mass = floor + np.exp(-distance / scale)
    mass[0, :] = mass[:, 0] = 1
    if exclude_stay:
        np.fill_diagonal(mass, 0)
    return mass / mass.sum(axis=1, keepdims=True)


def geometry_likelihood(row, layout, config):
    x, y = np.asarray(row.sensor[:2]) * [1920, 1080]
    centers = layout.geometry[:, :2] * [1920, 1080]
    d2 = np.square((centers - [x, y]) / config["hmm_sigma_px"]).sum(axis=1)
    logit = -.5 * d2
    logit[0] = config["unknown_logit"]
    return likelihood(logit), np.square(centers - [x, y]).sum(axis=1)


def likelihood(logits):
    return np.exp(np.clip(logits - logits.max(), -60, 0))


def winning_label(scores, aliases):
    return max(aliases, key=lambda label: float(scores[aliases[label]].sum()))


def hmm_and_spatial(rows, layouts, config, evaluation):
    hmm, spatial = [], []
    start = time.perf_counter()
    matrix = {key: transitions(table.geometry[:, :2] * [1920, 1080], config["geometry_transition_scale_px"],
                               evaluation["hmm_transition_uniform_floor"]) for key, table in layouts.items()}
    previous = None
    for row in rows:
        layout = layouts[row.layout]
        if row.reset:
            previous = np.full(len(layout.states), 1 / len(layout.states))
        state_prior = previous @ matrix[row.layout] if not row.reset else previous
        if row.valid:
            observation, d2 = geometry_likelihood(row, layout, config)
            spatial.append(layout.labels[1 + int(d2[1:].argmin())])
            probability = state_prior * observation
            hmm.append(winning_label(probability, layout.label_to_states))
        else:
            spatial.append(None)
            probability = state_prior
            hmm.append(None)
        previous = probability / probability.sum()
    return spatial, hmm, time.perf_counter() - start


def hazards(ages, delta, mu, scale):
    # The final overflow bin advances with a fixed end-of-grid hazard for that source.
    survival_ages = np.minimum(ages, ages[-2])[None, :]
    lower = log_survival(survival_ages, mu[:, None], scale)
    upper = log_survival(survival_ages + delta, mu[:, None], scale)
    return np.clip(-np.expm1(upper - lower), 0, 1)


def filter_step(posterior, hazard, matrix, bins_advanced, emission):
    step = int(bins_advanced)
    fraction = bins_advanced - step
    stays = posterior * (1 - hazard)
    updated = np.zeros_like(posterior)
    for shift, weight in ((step, 1 - fraction), (step + 1, fraction)):
        if weight == 0:
            continue
        split = min(stays.shape[1] - 1, max(stays.shape[1] - 1 - shift, 0))
        updated[:, shift:shift + split] += stays[:, :split] * weight
        updated[:, -1] += stays[:, split:].sum(axis=1) * weight
    updated[:, 0] += (posterior * hazard).sum(axis=1) @ matrix
    updated *= emission[:, None]
    return updated / updated.sum()


def duration_filter(rows, logits, layouts, public, parameters, config, evaluation):
    width = config["duration_age_step_ms"]
    ages = np.arange(0, config["duration_overflow_ms"] + 2 * width, width, dtype=np.float64)
    start_ages = [int(age / width) for age in config["duration_warm_start_ages_ms"]]
    clock_grid = evaluation["duration_timestamp_rounding_ms"]
    model = {}
    for key, state in public.items():
        mu, sigma = duration_parameters(state.zipf, parameters, evaluation["median_duration_bounds_ms"])
        transition = transitions(state.geometry, config["geometry_transition_scale_px"],
                                 evaluation["hmm_transition_uniform_floor"], exclude_stay=True)
        model[key] = (mu, sigma, transition)
    start = time.perf_counter()
    predictions = []
    previous = None
    cache = {}
    for i, row in enumerate(rows):
        layout, state = layouts[row.layout], public[row.layout]
        count = len(layout.states)
        if row.reset:
            previous = np.zeros((len(state.occurrences), len(ages)))
            previous[:, start_ages] = 1 / (len(state.occurrences) * len(start_ages))
        observation = likelihood(logits[i, :count]) if row.valid else np.ones(count)
        emission = state.mixing @ observation
        if row.reset:
            posterior = previous * emission[:, None]
            posterior /= posterior.sum()
        else:
            delta = round(row.sensor[3] / clock_grid) * clock_grid
            key = row.layout, delta
            mu, sigma, matrix = model[row.layout]
            if key not in cache:
                cache[key] = hazards(ages, delta, mu, sigma)
            posterior = filter_step(previous, cache[key], matrix, delta / width, emission)
        posterior_word = posterior.sum(axis=1)
        alias_score = posterior_word[state.slots] * observation / np.bincount(
            state.slots, weights=observation, minlength=len(state.occurrences))[state.slots]
        predictions.append(winning_label(alias_score, layout.label_to_states) if row.valid else None)
        previous = posterior
    return predictions, time.perf_counter() - start


def predict(model, batches, evaluation, state, device, count):
    started, clock = utc(), time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    scores = np.full((count, batches.geometry.shape[1]), np.nan, dtype=np.float32)
    normalizer = torch.tensor(state["normalization"], dtype=torch.float32, device=device)
    batch_size = evaluation["inference_microbatch"]
    cursor, retries = 0, 0
    indices = torch.arange(len(batches.sensor))
    observed = np.zeros(count, dtype=bool)
    with torch.inference_mode():
        while cursor < len(indices):
            selection = indices[cursor:cursor + batch_size]
            out_of_memory = False
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(*batches.inputs(selection, device, normalizer))
                logits = result.cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                out_of_memory = True
            if out_of_memory:
                batch_size = max(1, batch_size // 2)
                retries += 1
                gc.collect()
                torch.cuda.empty_cache()
                log("inference_oom_retried", seed=state["seed"], microbatch=batch_size)
                continue
            row_map = batches.output_rows[selection.numpy()]
            active = row_map >= 0
            capture_ids = row_map[active]
            if observed[capture_ids].any():
                raise RuntimeError("A validation row was emitted more than once")
            observed[capture_ids] = True
            scores[capture_ids] = logits[active]
            cursor += len(selection)
    torch.cuda.synchronize(device)
    if not observed.all() or not np.all(np.isfinite(scores[:, 0])):
        raise RuntimeError("CUDA output missing or invalid")
    return scores, {"cuda_start_utc": started, "cuda_end_utc": utc(),
                    "wall_seconds": time.perf_counter() - clock, "oom_retries": retries,
                    "final_microbatch": batch_size, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def relationship(a, b):
    if a is None or b is None:
        return "unresolved"
    if a[1] != b[1]:
        return "cross_line"
    distance = b[0] - a[0]
    if distance == 0:
        return "same_occurrence"
    return f"same_line_{'forward' if distance > 0 else 'backward'}_{'adjacent' if abs(distance) == 1 else 'skip'}"


def event_class(value):
    if value.endswith("_adjacent"):
        return "same_line_adjacent"
    if value.endswith("_skip"):
        return "same_line_skip"
    return value


def geometry_region(row, public):
    if not row.valid:
        return "invalid_webcam"
    x, y = np.asarray(row.sensor[:2]) * [1920, 1080]
    x, y = round(float(x), 6), round(float(y), 6)
    candidates = [word["bbox"] for word in public.occurrences[1:]
                  if word["bbox"][1] <= y <= word["bbox"][3]]
    if not candidates:
        return "outside_public_word_layout"
    if any(left <= x <= right for left, _, right, _ in candidates):
        return "inside_public_word_box"
    if min(box[0] for box in candidates) < x < max(box[2] for box in candidates):
        return "public_inter_word_gap"
    return "outside_public_word_layout"


def counts_for(counter):
    required = ["requested", "eligible", "supported", "unsupported", "missing_reference", "correct",
                "abstain_all", "abstain_eligible", "scored_eligible", "failed_eligible"]
    result = {key: counter[key] for key in required}
    result["accuracy"] = result["correct"] / result["eligible"] if result["eligible"] else None
    return result


def score(rows, predictions, layouts, public, evaluation):
    readers = {identity: f"reader_{i + 1}" for i, identity in enumerate(sorted({row.reader for row in rows}))}
    if len(readers) != 3:
        raise ValueError("Validation must contain exactly three readers")
    by_reader, lines, events, regions = (defaultdict(Counter) for _ in range(4))
    error_type, delay_trials = Counter(), defaultdict(list)
    delay_failed = Counter()
    previous_gold, previous_pred = None, None
    for i, (row, predicted) in enumerate(zip(rows, predictions, strict=True)):
        gold, ref_layout = row.label, layouts[row.layout]
        geometry = public[row.layout]
        gold_location, pred_location = geometry.label_locations.get(gold), geometry.label_locations.get(predicted)
        supported = gold is not None and gold in ref_layout.label_to_states
        correct = gold is not None and gold == predicted
        counter = by_reader[readers[row.reader]]
        counter["requested"] += 1
        counter["eligible"] += gold is not None
        counter["supported"] += supported
        counter["unsupported"] += gold is not None and not supported
        counter["missing_reference"] += gold is None
        counter["correct"] += correct
        counter["abstain_all"] += predicted is None
        counter["abstain_eligible"] += gold is not None and predicted is None
        counter["scored_eligible"] += gold is not None and predicted is not None
        counter["failed_eligible"] += gold is not None and not correct
        gold_axis = (f"line_{gold_location[1] + 1}" if gold_location else
                     ("missing_reference" if gold is None else "unsupported_or_ambiguous"))
        pred_axis = f"line_{pred_location[1] + 1}" if pred_location else ("abstain" if predicted is None else "ambiguous")
        lines[gold_axis][pred_axis] += 1
        region = regions[geometry_region(row, geometry)]
        region["requested"] += 1
        region["eligible"] += gold is not None
        region["correct"] += correct
        region["abstain"] += predicted is None
        if gold is not None and not correct:
            reason = ("unsupported_reference" if not supported else "abstain" if predicted is None
                      else relationship(gold_location, pred_location))
            error_type[reason] += 1
        if not row.reset:
            gold_event = event_class(relationship(previous_gold, gold_location))
            pred_event = event_class(relationship(previous_pred, pred_location))
            events[gold_event][pred_event] += 1
            if i > 0 and rows[i - 1].label is not None and gold is not None and gold != rows[i - 1].label:
                detected = False
                for marker in range(i, len(rows)):
                    subsequent = rows[marker]
                    if marker > i and (subsequent.reset or subsequent.label != gold or
                                       subsequent.time - row.time > evaluation["event_observation_horizon_ms"]):
                        break
                    if predictions[marker] == gold:
                        delay_trials[gold_event].append(subsequent.time - row.time)
                        detected = True
                        break
                if not detected:
                    delay_failed[gold_event] += 1
        previous_gold, previous_pred = gold_location, pred_location
    pooled = counts_for(sum(by_reader.values(), Counter()))
    detailed = {reader: counts_for(values) for reader, values in by_reader.items()}
    if (pooled["requested"], pooled["eligible"], pooled["supported"]) != (32392, 29282, 29243):
        raise ValueError("Validation accounting changed")
    if sum(error_type.values()) != pooled["failed_eligible"] or sum(sum(row.values()) for row in lines.values()) != pooled["requested"]:
        raise ValueError("Validation confusion counts do not reconcile")
    timing = {}
    for event in sorted(delay_failed.keys() | delay_trials.keys()):
        values = delay_trials[event]
        timing[event] = {"detected": len(values), "failed": delay_failed[event],
                         "detected_median_ms": float(np.median(values)) if values else None,
                         "detected_p90_ms": float(np.percentile(values, 90)) if values else None}
    return {"pooled": pooled, "per_reader": detailed,
            "macro_reader_accuracy": float(np.mean([values["accuracy"] for values in detailed.values()])),
            "error_type": dict(error_type), "line_confusion": lines, "event_confusion": events,
            "webcam_geometry_diagnostic": regions, "transition_detection": timing}


def write_metrics(path, models):
    fields = ["model", "correct", "eligible", "pooled_accuracy", "macro_reader_accuracy"]
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        for name in ("spatial", "hmm", "transformer", "transformer_zipf"):
            total = models[name]["pooled"]
            out.writerow({"model": name, "correct": total["correct"], "eligible": total["eligible"],
                          "pooled_accuracy": total["accuracy"], "macro_reader_accuracy": models[name]["macro_reader_accuracy"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False, parents=True)
    run_config = args.training / "config-before-results.json"
    config, training = read(run_config), read(args.training / "training.json")
    evaluation_config = args.out / "evaluation-config-before-results.json"
    evaluation_config.write_bytes(args.config.read_bytes())
    evaluation = read(evaluation_config)
    encoder_sha = digest(Path(__file__).with_name("webeye_gpu_20261203.py"))
    if encoder_sha != training["model_implementation_sha256"] or digest(run_config) != training["config_sha256"]:
        raise ValueError("Frozen model code or config changed after training")
    if (training["mode"] != "full" or evaluation["primary_seed"] != config["seeds"][0] or
        evaluation["duration_prior_mass_at_weight_one"] != 1):
        raise ValueError("Unexpected frozen evaluation configuration")
    log("prior_fit_start")
    prior_start = time.perf_counter()
    layouts = load_layouts(args.payload)
    public = lexical_layouts(args.lexical, layouts)
    train_rows = load_captures(args.payload, "train", layouts, config["gap_reset_ms"])
    fitted = fit_duration(train_rows, public, evaluation)
    del train_rows
    prior_path = args.out / "duration-prior-train-only.json"
    write(prior_path, fitted)
    reloaded = read(prior_path)
    if reloaded != fitted:
        raise RuntimeError("Duration prior parameter checkpoint failed exact reload")
    fitted.clear()
    prior_wall = time.perf_counter() - prior_start
    log("prior_fit_end", wall_seconds=prior_wall, bounded_visits=reloaded["bounded_visits"],
        fitted_slope=reloaded["zipf"]["slope"], checkpoint_sha256=digest(prior_path))
    rows = load_captures(args.payload, "validation", layouts, config["gap_reset_ms"])
    validation = make_batches(rows, layouts, config["window"])
    cuda_start = utc()
    device = enable_cuda()
    log("evaluation_cuda_start", cuda_start_utc=cuda_start)
    all_logits = {}
    resources = {}
    for run in training["runs"]:
        path = args.training / run["checkpoint"]
        if digest(path) != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint bytes differ from training receipt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        seed = state["seed"]
        if (state["config_sha256"], seed, state["epoch"]) != (training["config_sha256"], run["seed"], config["epochs"]):
            raise ValueError("Checkpoint config, seed or epoch mismatch")
        model = CausalTransformer(config["window"], config["hmm_sigma_px"], config["unknown_logit"]).to(device)
        model.load_state_dict(state["weights"])
        scores, stats = predict(model, validation, evaluation, state, device, len(rows))
        all_logits[seed], resources[seed] = scores, stats
        log("evaluation_seed_cuda_end", seed=seed, **stats)
        del model
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    cuda_end = utc()
    log("evaluation_cuda_end", cuda_end_utc=cuda_end)
    spatial, hmm, baseline_wall = hmm_and_spatial(rows, layouts, config, evaluation)
    results = {"spatial": score(rows, spatial, layouts, public, evaluation),
               "hmm": score(rows, hmm, layouts, public, evaluation)}
    seeds, filter_walls = {}, {}
    for seed, logits in all_logits.items():
        raw = [winning_label(likelihood(logits[i, :len(layouts[row.layout].states)]),
                             layouts[row.layout].label_to_states) if row.valid else None
               for i, row in enumerate(rows)]
        shared, shared_wall = duration_filter(rows, logits, layouts, public, reloaded["shared"], config, evaluation)
        zipf, zipf_wall = duration_filter(rows, logits, layouts, public, reloaded["zipf"], config, evaluation)
        predictions = {"transformer": raw, "transformer_shared_duration": shared, "transformer_zipf": zipf}
        seeds[seed] = {name: score(rows, pred, layouts, public, evaluation) for name, pred in predictions.items()}
        filter_walls[seed] = {"shared_duration_filter": shared_wall, "zipf_duration_filter": zipf_wall}
        for name, values in seeds[seed].items():
            log("model_score", seed=seed, model=name, correct=values["pooled"]["correct"],
                eligible=values["pooled"]["eligible"], macro_reader_accuracy=values["macro_reader_accuracy"])
    results.update(seeds[evaluation["primary_seed"]])
    write_metrics(args.out / "webeye_model_metrics.csv", results)
    write(args.out / "webeye_evaluation.json", {
        "schema": evaluation["schema"], "role": "validation only", "test_read": False,
        "scipy_version": scipy.__version__,
        "read_sha256": dict(PAYLOAD_HASHES, public_lexical_features=LEXICAL_HASH),
        "evaluation_config_sha256": digest(evaluation_config),
        "evaluation_implementation_sha256": digest(Path(__file__)),
        "training_config_sha256": training["config_sha256"], "training_receipt_sha256": digest(args.training / "training.json"),
        "prior_sha256": digest(prior_path), "prior_reload_parameters_exact": True,
        "prior_wall_seconds_including_local_io_and_fit": prior_wall,
        "primary_seed": evaluation["primary_seed"], "primary_results": results, "results_by_seed": seeds,
        "hmm_and_spatial_cpu_wall_seconds": baseline_wall,
        "cuda_start_utc": cuda_start, "cuda_end_utc": cuda_end, "cuda_resources_by_seed": resources,
        "duration_cpu_wall_seconds_by_seed": filter_walls, "command": sys.argv,
        "whitespace_reference": "unavailable; public geometry categories are predictor-side diagnostics",
        "individual_identifiers_exported": False,
    })
    log("evaluation_complete", primary_seed=evaluation["primary_seed"], validation_requested=len(rows))


if __name__ == "__main__":
    main()
