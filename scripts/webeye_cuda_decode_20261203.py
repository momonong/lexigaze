"""Run CUDA decoders against the frozen WebEye validation CPU oracle."""

from __future__ import annotations

import argparse
import gc
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from webeye_eval_20261203 import (
    duration_filter, geometry_likelihood, hmm_and_spatial, lexical_layouts, likelihood, predict,
    score, transitions, winning_label, write_metrics,
)
from webeye_gpu_20261203 import (
    CausalTransformer, digest, enable_cuda, load_captures, load_layouts, log, make_batches, read, utc, write,
)


def segments(rows):
    starts = [i for i, row in enumerate(rows) if row.reset]
    return sorted(zip(starts, starts[1:] + [len(rows)]), key=lambda span: span[1] - span[0])


def gpu_age_step(posterior, hazard, matrix, advance, emission):
    """Move stay mass to interpolated ages and departing mass to new words at age 0."""
    ages = torch.arange(posterior.shape[-1], device=posterior.device)
    overflow = ages[-1]
    shift = advance.floor().long()
    fraction = advance - shift
    stays = posterior * (1 - hazard)
    updated = torch.zeros_like(posterior)
    for offset, weight in ((0, 1 - fraction), (1, fraction)):
        increments = shift + offset
        source = ages[None, :] - increments[:, None]
        keep = (source >= 0) & (ages[None, :] < overflow)
        gathered = stays.gather(2, source.clamp_min(0)[:, None, :].expand_as(stays))
        updated += gathered * keep[:, None, :] * weight[:, None, None]
        onto_overflow = ages[None, :] >= (overflow - increments[:, None])
        updated[:, :, -1] += (stays * onto_overflow[:, None, :]).sum(2) * weight[:, None]
    departure = (posterior * hazard).sum(2)
    updated[:, :, 0] += (departure[:, None, :] @ matrix).squeeze(1)
    updated *= emission[:, :, None]
    return updated / updated.sum((1, 2), keepdim=True)


class DecoderAssets:
    """Pad per-public-layout arrays once. The layouts contain no sensor or reference rows."""

    def __init__(self, layouts, public, config, evaluation, device):
        self.device, self.config, self.evaluation = device, config, evaluation
        self.layouts = list(layouts)
        self.layout_index = {key: i for i, key in enumerate(self.layouts)}
        self.label_table = [list(layouts[key].label_to_states) for key in self.layouts]
        if any(order[0] is not None for order in self.label_table):
            raise ValueError("Abstention must occupy compact label 0")
        n = len(layouts)
        k = max(len(layout.states) for layout in layouts.values())
        w = max(len(layout.occurrences) for layout in public.values())
        geometry = np.zeros((n, k, 2), dtype=np.float64)
        c_mask = np.zeros((n, k), dtype=bool)
        l_mask = np.zeros((n, k), dtype=bool)
        label_map = np.zeros((n, k), dtype=np.int64)
        merge = np.zeros((n, k, k), dtype=np.float64)
        slots = np.zeros((n, k), dtype=np.int64)
        occ_geometry = np.zeros((n, w, 2), dtype=np.float64)
        occ_mask = np.zeros((n, w), dtype=bool)
        occ_zipf = np.full((n, w), np.nan, dtype=np.float64)
        mixing = np.zeros((n, w, k), dtype=np.float64)
        for i, key in enumerate(self.layouts):
            layout, occurrence = layouts[key], public[key]
            states, words = len(layout.states), len(occurrence.occurrences)
            geometry[i, :states] = layout.geometry[:, :2] * [1920, 1080]
            c_mask[i, :states] = True
            l_mask[i, :len(self.label_table[i])] = True
            for label_id, label in enumerate(self.label_table[i]):
                indices = layout.label_to_states[label]
                merge[i, indices, label_id] = 1
                label_map[i, indices] = label_id
            slots[i, :states] = occurrence.slots
            occ_geometry[i, :words] = occurrence.geometry
            occ_mask[i, :words] = True
            occ_zipf[i, :words] = occurrence.zipf
            mixing[i, :words, :states] = occurrence.mixing
        self.geometry = self.tensor(geometry)
        self.c_mask = self.tensor(c_mask)
        self.l_mask = self.tensor(l_mask)
        self.label_map, self.merge = self.tensor(label_map), self.tensor(merge)
        self.occ_geometry, self.occ_mask = self.tensor(occ_geometry), self.tensor(occ_mask)
        self.occ_zipf, self.slots = self.tensor(occ_zipf), self.tensor(slots)
        self.mixing = self.tensor(mixing)
        self.alias_count = (self.mixing > 0).sum(2)
        self.scale = self.tensor(np.asarray(config["hmm_sigma_px"], dtype=np.float64))

    def tensor(self, array):
        return torch.from_numpy(array).to(self.device)

    def transition(self, centers, mask, remove_stay):
        distance = (centers[:, :, None] - centers[:, None, :]).square().sum(-1).sqrt()
        weights = self.evaluation["hmm_transition_uniform_floor"] + (-distance / self.config["geometry_transition_scale_px"]).exp()
        weights[:, 0, :] = weights[:, :, 0] = 1
        if remove_stay:
            weights.diagonal(dim1=1, dim2=2).zero_()
        weights *= mask[:, :, None] & mask[:, None, :]
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-300)


def pack(rows, selected, assets, logits=None):
    batch_size, time_steps = len(selected), max(stop - start for start, stop in selected)
    valid = np.zeros((batch_size, time_steps), dtype=bool)
    sensor = np.zeros((batch_size, time_steps, 2), dtype=np.float64)
    layout = np.zeros(batch_size, dtype=np.int64)
    elapsed = np.zeros((batch_size, time_steps), dtype=np.float64)
    batch_logits = None if logits is None else np.full((batch_size, time_steps, logits.shape[-1]), -np.inf, dtype=np.float64)
    for i, (start, stop) in enumerate(selected):
        layout[i] = assets.layout_index[rows[start].layout]
        data = rows[start:stop]
        length = stop - start
        valid[i, :length] = [row.valid for row in data]
        sensor[i, :length] = [[row.sensor[0] * 1920, row.sensor[1] * 1080] for row in data]
        elapsed[i, :length] = [row.sensor[3] for row in data]
        if logits is not None:
            batch_logits[i, :length] = logits[start:stop]
    tensor = assets.tensor
    return tensor(layout), tensor(valid), tensor(sensor), elapsed, None if batch_logits is None else tensor(batch_logits)


def observations(logits, valid, mask):
    # Padded rows never enter assembly. Their scores still need finite arithmetic in the recurrence.
    logits = torch.where(valid[:, :, None], logits, 0)
    logits = logits.masked_fill(~mask[:, None, :], -torch.inf)
    values = (logits - logits.amax(dim=2, keepdim=True)).clamp(min=-60, max=0).exp()
    return values.masked_fill(~mask[:, None, :], 0)


def choices(scores, layout, valid, assets):
    strict = (scores @ assets.merge[layout]).masked_fill(~assets.l_mask[layout, None, :], -torch.inf)
    first_two = strict.topk(2, dim=2).values
    index = strict.argmax(dim=2).masked_fill(~valid, 0)
    margin = (first_two[:, :, 0] - first_two[:, :, 1]).masked_fill(~valid, 0)
    return index, margin


def unpad(chunks, indices, margin):
    indices, margin = indices.cpu().numpy(), margin.cpu().numpy()
    return [(np.arange(start, stop), indices[i, :stop-start], margin[i, :stop-start])
            for i, (start, stop) in enumerate(chunks)]


def decode_geometry(rows, chunks, assets, method):
    layout, valid, xy, _, _ = pack(rows, chunks, assets)
    mask = assets.c_mask[layout]
    offset = xy[:, :, None] - assets.geometry[layout, None]
    if method == "spatial":
        available = mask.clone()
        available[:, 0] = False
        d2 = offset.square().sum(dim=3).masked_fill(~available[:, None, :], torch.inf)
        state = d2.argmin(dim=2)
        margin = d2.topk(2, dim=2, largest=False).values.diff(dim=2).squeeze(2).masked_fill(~valid, 0)
        ordinal = assets.label_map[layout].gather(1, state).masked_fill(~valid, 0)
        return unpad(chunks, ordinal, margin)

    emission_logit = -.5 * (offset / assets.scale).square().sum(dim=3)
    emission_logit[:, :, 0] = assets.config["unknown_logit"]
    observation = observations(emission_logit, valid, mask)
    matrix = assets.transition(assets.geometry[layout], mask, remove_stay=False)
    first = mask / mask.sum(1, keepdim=True).to(torch.float64)
    posterior = first
    history = torch.empty_like(observation)
    for step in range(valid.shape[1]):
        prior = first if step == 0 else (posterior[:, None] @ matrix).squeeze(1)
        unnormalized = prior * observation[:, step]
        history[:, step] = unnormalized
        posterior = unnormalized / unnormalized.sum(1, keepdim=True)
    return unpad(chunks, *choices(history, layout, valid, assets))


def decode_transformer(rows, chunks, assets, logits):
    layout, valid, _, _, values = pack(rows, chunks, assets, logits)
    observation = observations(values, valid, assets.c_mask[layout])
    return unpad(chunks, *choices(observation, layout, valid, assets))


def gpu_hazards(elapsed, layout, assets, coefficient, ages):
    grid = assets.evaluation["duration_timestamp_rounding_ms"]
    rounded = np.asarray([[round(value / grid) * grid for value in row] for row in elapsed])
    layout_cpu = layout.cpu().numpy()
    entries, keys = [], {}
    lookup = np.zeros_like(rounded, dtype=np.int64)
    for i, layout_id in enumerate(layout_cpu):
        for t, value in enumerate(rounded[i]):
            key = layout_id, value
            if key not in keys:
                keys[key] = len(entries)
                entries.append(key)
            lookup[i, t] = keys[key]
    types, deltas = zip(*entries, strict=True)
    types = assets.tensor(np.asarray(types, dtype=np.int64))
    deltas = assets.tensor(np.asarray(deltas, dtype=np.float64))
    zipf = assets.occ_zipf[types]
    centered = torch.where(torch.isfinite(zipf), zipf - coefficient["zipf_center"], 0)
    bounds = np.log(assets.evaluation["median_duration_bounds_ms"])
    mu = (coefficient["mu"] + coefficient["slope"] * centered).clamp(*bounds)
    survival_age = ages.clamp(max=ages[-2])
    start = torch.special.log_ndtr((mu[:, :, None] - survival_age.log()) / coefficient["sigma"])
    end = torch.special.log_ndtr((mu[:, :, None] - (survival_age + deltas[:, None])[:, None].log()) / coefficient["sigma"])
    return (-torch.expm1(end - start)).clamp(0, 1), assets.tensor(lookup), assets.tensor(rounded)


def decode_duration(rows, chunks, assets, logits, coefficient):
    layout, valid, _, elapsed, values = pack(rows, chunks, assets, logits)
    observations_all = observations(values, valid, assets.c_mask[layout])
    mixture = assets.mixing[layout]
    emission = observations_all @ mixture.transpose(1, 2)
    occ_mask = assets.occ_mask[layout]
    matrix = assets.transition(assets.occ_geometry[layout], occ_mask, remove_stay=True)
    spacing = assets.config["duration_age_step_ms"]
    age = torch.arange(0, assets.config["duration_overflow_ms"] + 2 * spacing, spacing,
                       device=assets.device, dtype=torch.float64)
    hazard, hazard_index, deltas = gpu_hazards(elapsed, layout, assets, coefficient, age)
    start = [int(value / spacing) for value in assets.config["duration_warm_start_ages_ms"]]
    posterior = torch.zeros((*occ_mask.shape, len(age)), device=assets.device, dtype=torch.float64)
    posterior[:, :, start] = (occ_mask / (occ_mask.sum(dim=1, keepdim=True).to(torch.float64) * len(start)))[:, :, None]
    posterior *= emission[:, 0, :, None]
    posterior /= posterior.sum((1, 2), keepdim=True)
    history = torch.empty_like(emission)
    history[:, 0] = posterior.sum(2)
    for step in range(1, valid.shape[1]):
        posterior = gpu_age_step(posterior, hazard[hazard_index[:, step]], matrix, deltas[:, step] / spacing,
                                 emission[:, step])
        history[:, step] = posterior.sum(2)
    slots = assets.slots[layout, None, :].expand(-1, values.shape[1], -1)
    alias_likelihood_total = (emission * assets.alias_count[layout, None]).gather(2, slots)
    alias_posterior = history.gather(2, slots) * observations_all / alias_likelihood_total.clamp_min(1e-300)
    return unpad(chunks, *choices(alias_posterior, layout, valid, assets))


def decode_batched(chunks, expected, initial_batch, kernel, device):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started, clock = utc(), time.perf_counter()
    decisions, margin = np.full(expected, -1, dtype=np.int64), np.full(expected, np.nan)
    cursor, batch_size, retries = 0, initial_batch, 0
    while cursor < len(chunks):
        selected = chunks[cursor:cursor + batch_size]
        out_of_memory = False
        try:
            decoded = kernel(selected)
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 1:
                raise
            out_of_memory = True
        if out_of_memory:
            batch_size = max(1, min(len(selected), batch_size) // 2)
            retries += 1
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            log("decode_oom_retried", next_microbatch=batch_size, processed_segments=cursor)
            continue
        for indices, output, top_gap in decoded:
            if (decisions[indices] >= 0).any():
                raise RuntimeError("A validation row emitted twice")
            decisions[indices], margin[indices] = output, top_gap
        cursor += len(selected)
    if cuda:
        torch.cuda.synchronize(device)
    if (decisions < 0).any() or np.isnan(margin).any():
        raise RuntimeError("CUDA decoder did not emit every validation row")
    resource = {"start_utc": started, "end_utc": utc(), "wall_seconds": time.perf_counter() - clock,
                "initial_segment_microbatch": initial_batch, "final_segment_microbatch": batch_size, "oom_retries": retries}
    if cuda:
        resource.update({"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                         "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
    return decisions, margin, resource


def parity(rows, actual, expected, margin, layouts):
    diagnostics = Counter()
    disagreements = []
    for i, (row, cuda, cpu) in enumerate(zip(rows, actual, expected, strict=True)):
        diagnostics["requested"] += 1
        gold_eligible = row.label is not None
        unsupported = gold_eligible and row.label not in layouts[row.layout].label_to_states
        diagnostics["eligible"] += gold_eligible
        diagnostics["unsupported"] += unsupported
        diagnostics["invalid_webcam"] += not row.valid
        diagnostics["abstain_cpu"] += cpu is None
        diagnostics["abstain_cuda"] += cuda is None
        if cuda != cpu:
            diagnostics["disagreements"] += 1
            diagnostics["disagreements_eligible"] += gold_eligible
            diagnostics["disagreements_unsupported"] += unsupported
            diagnostics["disagreements_touching_abstention"] += cuda is None or cpu is None
            disagreements.append(margin[i])
    for key in ("disagreements", "disagreements_eligible", "disagreements_unsupported", "disagreements_touching_abstention"):
        diagnostics.setdefault(key, 0)
    return dict(diagnostics) | {
        "top_score_gap_units": "method-specific internal ranking score",
        "mismatch_top_score_gap_max": float(max(disagreements)) if disagreements else None,
        "mismatch_top_score_gap_below_1e_10": sum(bool(value < 1e-10) for value in disagreements),
    }


def hmm_ties(rows, cuda, cpu, layouts, public, config, evaluation):
    """Diagnose differing CPU and CUDA HMM choices from the original predictor math."""
    matrix = {key: transitions(table.geometry[:, :2] * [1920, 1080],
                               config["geometry_transition_scale_px"],
                               evaluation["hmm_transition_uniform_floor"])
              for key, table in layouts.items()}
    diagnostics = Counter()
    cpu_gaps = []
    previous = None
    for row, actual, expected in zip(rows, cuda, cpu, strict=True):
        layout = layouts[row.layout]
        if row.reset:
            previous = np.full(len(layout.states), 1 / len(layout.states))
        prior = previous if row.reset else previous @ matrix[row.layout]
        unnormalized = prior * geometry_likelihood(row, layout, config)[0] if row.valid else prior
        if actual != expected:
            if not row.valid or winning_label(unnormalized, layout.label_to_states) != expected:
                raise RuntimeError("HMM diagnostics diverge from CPU oracle")
            original_score = unnormalized[layout.label_to_states[expected]].sum()
            alternate_score = unnormalized[layout.label_to_states[actual]].sum()
            cpu_gap = float(original_score - alternate_score)
            cpu_gaps.append(cpu_gap)
            expected_boxes = sorted(tuple(layout.states[i]["bbox"] or ()) for i in layout.label_to_states[expected])
            actual_boxes = sorted(tuple(layout.states[i]["bbox"] or ()) for i in layout.label_to_states[actual])
            a = public[row.layout].label_locations.get(expected)
            b = public[row.layout].label_locations.get(actual)
            diagnostics["equal_public_bbox_sets"] += expected_boxes == actual_boxes
            diagnostics["same_public_occurrence"] += a is not None and b is not None and a[:2] == b[:2]
            diagnostics["oracle_bitwise_equal"] += cpu_gap == 0
            diagnostics["oracle_gap_within_1e_15"] += cpu_gap <= 1e-15
        previous = unnormalized / unnormalized.sum()
    return {key: diagnostics[key] for key in ("equal_public_bbox_sets", "same_public_occurrence",
                                               "oracle_bitwise_equal", "oracle_gap_within_1e_15")} | {
        "oracle_absolute_score_gap_max": max(cpu_gaps) if cpu_gaps else None,
        "oracle_absolute_score_gap_min": min(cpu_gaps) if cpu_gaps else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--segment-microbatch", type=int, default=64)
    args = parser.parse_args()
    if args.segment_microbatch < 1:
        raise ValueError("segment microbatch must be positive")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False, parents=True)
    original = read(args.evaluation / "webeye_evaluation.json")
    training = read(args.training / "training.json")
    config_path = args.training / "config-before-results.json"
    evaluation_path = args.evaluation / "evaluation-config-before-results.json"
    prior_path = args.evaluation / "duration-prior-train-only.json"
    original_files = {
        "training_config": (config_path, training["config_sha256"]),
        "evaluation_config": (evaluation_path, original["evaluation_config_sha256"]),
        "prior_checkpoint": (prior_path, original["prior_sha256"]),
        "training_receipt": (args.training / "training.json", original["training_receipt_sha256"]),
        "training_code": (Path(__file__).with_name("webeye_gpu_20261203.py"), training["model_implementation_sha256"]),
        "evaluation_code": (Path(__file__).with_name("webeye_eval_20261203.py"), original["evaluation_implementation_sha256"]),
    }
    for dataset in ("training_config", "evaluation_config", "prior_checkpoint", "training_receipt",
                    "training_code", "evaluation_code"):
        path, expected = original_files[dataset]
        if digest(path) != expected:
            raise ValueError(f"Original {dataset} hash mismatch")
    config, evaluation, prior = read(config_path), read(evaluation_path), read(prior_path)
    seed = original["primary_seed"]
    if seed != evaluation["primary_seed"] or prior["split"] != "train" or original["test_read"] or training["test_read"]:
        raise ValueError("Unexpected split, primary seed, or prior scope")
    ckpt = next(run for run in training["runs"] if run["seed"] == seed)
    checkpoint = args.training / ckpt["checkpoint"]
    if digest(checkpoint) != ckpt["checkpoint_sha256"]:
        raise ValueError("Original model checkpoint hash mismatch")
    layouts = load_layouts(args.payload)
    public = lexical_layouts(args.lexical, layouts)
    rows = load_captures(args.payload, "validation", layouts, config["gap_reset_ms"])
    chunks = segments(rows)
    validation = make_batches(rows, layouts, config["window"])
    cuda_start = utc()
    log("cuda_decode_pipeline_start", seed=seed, cuda_start_utc=cuda_start)
    device = enable_cuda()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    assets = DecoderAssets(layouts, public, config, evaluation, device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["seed"], state["epoch"], state["config_sha256"]) != (seed, config["epochs"], training["config_sha256"]):
        raise ValueError("Checkpoint embedded seed, epoch or config mismatch")
    model = CausalTransformer(config["window"], config["hmm_sigma_px"], config["unknown_logit"]).to(device)
    model.load_state_dict(state["weights"])
    logits, encoder = predict(model, validation, evaluation, state, device, len(rows))
    del model
    log("cuda_decode_encoder_complete", **encoder)
    methods = {
        "spatial": lambda batch: decode_geometry(rows, batch, assets, "spatial"),
        "hmm": lambda batch: decode_geometry(rows, batch, assets, "hmm"),
        "transformer": lambda batch: decode_transformer(rows, batch, assets, logits),
        "transformer_shared_duration": lambda batch: decode_duration(rows, batch, assets, logits, prior["shared"]),
        "transformer_zipf": lambda batch: decode_duration(rows, batch, assets, logits, prior["zipf"]),
    }
    actuals, margins, resources = {}, {}, {}
    row_layout = [assets.layout_index[row.layout] for row in rows]
    with torch.inference_mode():
        for method, kernel in methods.items():
            log("cuda_decode_method_start", method=method)
            compact, margins[method], resources[method] = decode_batched(chunks, len(rows), args.segment_microbatch, kernel, device)
            actuals[method] = [assets.label_table[k][value] for k, value in zip(row_layout, compact, strict=True)]
            log("cuda_decode_method_end", method=method, **resources[method])
    cuda_end = utc()
    log("cuda_decode_pipeline_end", cuda_end_utc=cuda_end)
    cpu_spatial, cpu_hmm, _ = hmm_and_spatial(rows, layouts, config, evaluation)
    baselines = {"spatial": cpu_spatial, "hmm": cpu_hmm}
    baselines["transformer"] = [
        winning_label(likelihood(logits[i, :len(layouts[row.layout].states)]), layouts[row.layout].label_to_states)
        if row.valid else None for i, row in enumerate(rows)
    ]
    for method, coefficient in (("transformer_shared_duration", prior["shared"]), ("transformer_zipf", prior["zipf"])):
        baselines[method], _ = duration_filter(rows, logits, layouts, public, coefficient, config, evaluation)
    metrics, comparison = {}, {}
    for method, labels in actuals.items():
        metrics[method] = score(rows, labels, layouts, public, evaluation)
        replay = score(rows, baselines[method], layouts, public, evaluation)
        comparison[method] = parity(rows, labels, baselines[method], margins[method], layouts) | {
            "cpu_reproduces_original_aggregate": replay == original["primary_results"][method],
            "cuda_matches_cpu_aggregate": metrics[method] == replay,
        }
        if method == "hmm":
            comparison[method]["predictor_only_tie_diagnostics"] = hmm_ties(
                rows, labels, baselines[method], layouts, public, config, evaluation)
        log("decode_parity", method=method, **comparison[method])
    exact = all(not value["disagreements"] and value["cpu_reproduces_original_aggregate"]
                and value["cuda_matches_cpu_aggregate"] for value in comparison.values())
    write_metrics(args.out / "webeye_model_metrics.csv", metrics)
    write(args.out / "cuda_decode_parity.json", {
        "schema": "webeye-cuda-decode-parity-20261203-v1", "aggregate_only": True, "exact_parity": exact,
        "test_read": False, "train_input_read": False, "training_executed": False, "seed": seed,
        "gpu": torch.cuda.get_device_name(device), "gpu_device": str(device), "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda, "cuda_start_utc": cuda_start, "cuda_end_utc": cuda_end,
        "precision": "Original BF16 autocast Transformer with FP32 logits; FP64 distance, transitions and posterior to preserve NumPy/SciPy oracle precision",
        "hmm_ranking": "Sum strict aliases before normalization; propagate normalized posterior; first public label in frozen order wins exact score ties",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "validation_requested": len(rows), "segment_count": len(chunks), "max_segment_captures": max(b-a for a,b in chunks),
        "comparison": comparison, "cuda_metrics": metrics, "cuda_method_resources": resources,
        "shared_encoder_cuda_resources": encoder, "out_of_memory_policy": "retry untouched consecutive segments after halving microbatch, raise at one segment",
        "source_sha256": {key: value[1] for key, value in original_files.items()} |
        {"model_checkpoint": ckpt["checkpoint_sha256"], "original_validation_receipt": digest(args.evaluation / "webeye_evaluation.json"),
         "implementation": digest(Path(__file__))},
        "command": sys.argv,
    })
    log("cuda_decode_parity_complete", exact_parity=exact)
    if not exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
