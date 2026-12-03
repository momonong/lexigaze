"""Offline CPU preparation and CUDA-only WebEye causal encoder training."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn


SPLIT_TOTALS = {"train": (160422, 151480, 151255), "validation": (32392, 29282, 29243)}
PAYLOAD_HASHES = {
    "candidates.json": "a016e3230eab187b9b7b2d0e267e69cc5db65261a45c9b642db64efa813891ba",
    "train/predictors.csv": "3223b98b9e07fcbcfa93747b5a730b1e1f1e94f0d930182b7c8d00629e662c6e",
    "train/reference.csv": "6ef61856702ace9e1c78f662c91be4f63b28b03ce44be8a030227ab83c73c8bf",
    "validation/predictors.csv": "724ced457d1fe8efc4589a696a96ef17ebb60a3f9f59033ec8897dfddd08dc31",
    "validation/reference.csv": "b93377d7e50097093117db9699fdb781d98e389fe6a5da84a96e847dff36ac82",
}
LEXICAL_HASH = "c6a1b0521266796bd6f9d90fd04e7d96695320cfdcb7b276c84e066077961e75"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log(event, **fields):
    print(json.dumps({"utc": utc(), "event": event, **fields}, allow_nan=False), flush=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def strict_label(position, word):
    position = number(position)
    word = unicodedata.normalize("NFC", word or "").strip()
    if not math.isfinite(position) or not position.is_integer() or position < 1 or word in {"", "NA"}:
        return None
    return int(position), word


@dataclass
class Layout:
    states: list
    geometry: np.ndarray
    labels: list
    label_to_states: dict


@dataclass
class Capture:
    trial: str
    reader: str
    layout: str
    time: float
    label: tuple | None
    sensor: tuple
    valid: bool
    reset: bool


def load_layouts(payload):
    path = payload / "candidates.json"
    if digest(path) != PAYLOAD_HASHES[path.name]:
        raise ValueError("Frozen candidate geometry drift")
    layouts = {}
    for key, table in read(path)["tables"].items():
        state_labels, features = [], []
        by_label = defaultdict(list)
        for idx, state in enumerate(table["states"]):
            label = strict_label(state["position"], state["word"])
            state_labels.append(label)
            by_label[label].append(idx)
            if state["bbox"] is None:
                features.append([0] * 6)
            else:
                x1, y1, x2, y2 = state["bbox"]
                features.append([((x1 + x2) / 2) / 1920, ((y1 + y2) / 2) / 1080,
                                 (x2 - x1) / 1920, (y2 - y1) / 1080,
                                 state["position"] / 16, (state["line"] + 1) / 6])
        layouts[key] = Layout(table["states"], np.asarray(features, dtype=np.float32),
                              state_labels, dict(by_label))
    return layouts


def load_captures(payload, split, layouts, gap_ms):
    expected = SPLIT_TOTALS[split]
    predictor_path, reference_path = (payload / split / name for name in ("predictors.csv", "reference.csv"))
    for path in (predictor_path, reference_path):
        if digest(path) != PAYLOAD_HASHES[path.relative_to(payload).as_posix()]:
            raise ValueError("Frozen split input drift")
    captures = []
    seen_rows, completed_trials = set(), set()
    last_trial, last_clock = None, math.nan
    with predictor_path.open(encoding="utf-8", newline="") as predictors:
        with reference_path.open(encoding="utf-8", newline="") as references:
            paired = zip(csv.DictReader(predictors), csv.DictReader(references), strict=True)
            for predictor, reference in paired:
                for key in ("row_id", "source_record", "trial_id", "task", "participant_id", "item_id"):
                    if predictor[key] != reference[key]:
                        raise ValueError("Reference and predictor row identity mismatch")
                if predictor["task"] != "Freq_sentences" or predictor["row_id"] in seen_rows:
                    raise ValueError("Unexpected task or duplicate predictor row")
                seen_rows.add(predictor["row_id"])
                side = {"low": "LF", "high": "HF"}[predictor["frequency"]]
                layout_key = f"Freq_sentences:{predictor['item_id']}:{side}"
                trial = predictor["trial_id"]
                timestamp = number(predictor["capture_unix_ms"])
                delta = timestamp - last_clock
                reset = trial != last_trial or not (0 < delta <= gap_ms)
                if trial != last_trial:
                    if trial in completed_trials:
                        raise ValueError("A trial reappeared after its contiguous stream closed")
                    completed_trials.add(trial)
                elif captures[-1].layout != layout_key or captures[-1].reader != predictor["participant_id"]:
                    raise ValueError("Trial identity changed within a stream")
                elif math.isfinite(delta) and delta <= 0:
                    raise ValueError("Frozen predictor contains nonmonotonic clock")
                x, y, confidence = (number(predictor[field]) for field in ("x_px", "y_px", "confidence"))
                valid = all(map(math.isfinite, (x, y, timestamp, confidence))) and 0 < confidence <= 1
                sensor = ((x / 1920 if valid else 0), (y / 1080 if valid else 0),
                          confidence if valid else 0, 0 if reset else delta, float(valid))
                label = strict_label(reference["author_reference_position"], reference["author_reference_word"])
                captures.append(Capture(trial, predictor["participant_id"], layout_key,
                                        timestamp, label, sensor, valid, reset))
                last_trial, last_clock = trial, timestamp
    eligible = sum(row.label is not None for row in captures)
    supported = sum(row.label is not None and row.label in layouts[row.layout].label_to_states
                    for row in captures)
    counts = len(captures), eligible, supported
    if counts != expected:
        raise ValueError(f"Frozen denominator drift: {counts} != {expected}")
    return captures


def ranges(length, width):
    return [(max(0, first - width + 1), first, min(first + width, length))
            for first in range(0, length, width)]


def context_mask(length, context, device):
    positions = torch.arange(length, device=device)
    offset = positions[:, None] - positions[None, :]
    return (offset < 0) | (offset >= context)


class CausalTransformer(nn.Module):
    def __init__(self, window, sigma=(150, 120), unknown_logit=-4):
        super().__init__()
        self.window = window
        self.unknown_logit = unknown_logit
        self.sigma = tuple(sigma)
        hidden = 32
        self.sensor = nn.Linear(5, hidden)
        layer = nn.TransformerEncoderLayer(hidden, 2, hidden * 2, 0,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.candidate = nn.Sequential(nn.Linear(6, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.query = nn.Linear(hidden, hidden)

    def forward(self, sensor, normalized, geometry, candidate_mask):
        mask = context_mask(sensor.shape[1], self.window, sensor.device)
        out = self.encoder(self.sensor(normalized), mask=mask, is_causal=False)
        keys = self.candidate(geometry)
        residual = torch.einsum("bth,bkh->btk", self.query(out), keys).float() / math.sqrt(out.shape[-1])
        dx = (sensor[:, :, None, 0] - geometry[:, None, :, 0]) * (1920 / self.sigma[0])
        dy = (sensor[:, :, None, 1] - geometry[:, None, :, 1]) * (1080 / self.sigma[1])
        baseline = -.5 * (dx.square() + dy.square())
        baseline[:, :, 0] = self.unknown_logit
        return (baseline + residual).masked_fill(~candidate_mask[:, None, :], -torch.inf)


def marginal_loss(logits, labels, weight=None, denominator=None):
    supervised = labels.any(dim=-1)
    if weight is None:
        weight = torch.ones_like(logits[:, :, 0])
    if denominator is None:
        denominator = weight.masked_fill(~supervised, 0).sum()
    # Give unsupervised rows finite intermediate values before multiplying by zero.
    safe_labels = labels | (~supervised[:, :, None])
    normalizer = torch.logsumexp(logits, dim=-1)
    selected = torch.logsumexp(logits.masked_fill(~safe_labels, -torch.inf), dim=-1)
    return ((normalizer - selected) * weight).sum() / denominator.clamp_min(1e-12)


@dataclass
class Batches:
    sensor: torch.Tensor
    geometry: torch.Tensor
    candidates: torch.Tensor
    labels: torch.Tensor
    weight: torch.Tensor
    output_rows: np.ndarray

    def inputs(self, indices, device, normalizer):
        raw = self.sensor[indices].to(device)
        return raw, (raw - normalizer[0]) / normalizer[1], self.geometry[indices].to(device), self.candidates[indices].to(device)


def make_batches(rows, layouts, width, training=False):
    starts = [i for i, row in enumerate(rows) if row.reset]
    ends = starts[1:] + [len(rows)]
    chunks = [(start + left, start + first, start + stop)
              for start, end in zip(starts, ends, strict=True)
              for left, first, stop in ranges(end - start, width)]
    seq = width * 2 - 1
    k = max(len(layout.states) for layout in layouts.values())
    sensors = np.zeros((len(chunks), seq, 5), dtype=np.float32)
    geometry = np.zeros((len(chunks), k, 6), dtype=np.float32)
    candidate = np.zeros((len(chunks), k), dtype=np.bool_)
    labels = np.zeros((len(chunks), seq, k), dtype=np.bool_)
    weights = np.zeros((len(chunks), seq), dtype=np.float32)
    output_rows = np.full((len(chunks), seq), -1, dtype=np.int64)
    trial_sizes = Counter((row.reader, row.trial) for row in rows)
    trial_counts = Counter(reader for reader, _ in trial_sizes)
    for i, (left, first, stop) in enumerate(chunks):
        layout = layouts[rows[left].layout]
        sensors[i, :stop-left] = [row.sensor for row in rows[left:stop]]
        geometry[i, :len(layout.states)] = layout.geometry
        candidate[i, :len(layout.states)] = True
        output_rows[i, first-left:stop-left] = np.arange(first, stop)
        if training:
            for j in range(first, stop):
                row = rows[j]
                if not row.valid or row.label is None:
                    continue
                aliases = layout.label_to_states.get(row.label, ())
                if aliases:
                    labels[i, j-left, list(aliases)] = True
                    weights[i, j-left] = 1 / (trial_counts[row.reader] * trial_sizes[(row.reader, row.trial)])
    data = [sensors, geometry, candidate, labels, weights]
    return Batches(*(torch.from_numpy(array) for array in data), output_rows)


def enable_cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required; no CPU fallback")
    device = torch.device("cuda:0")
    if "RTX 5090 Laptop" not in torch.cuda.get_device_name(device):
        raise RuntimeError("CUDA:0 is outside the authorized device")
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def atomic_checkpoint(path, content):
    staged = path.with_suffix(".next")
    torch.save(content, staged)
    staged.replace(path)


def train_pass(model, optimizer, batches, indices, normalizer, device, microbatch, grad_clip):
    weights = batches.weight[indices]
    denominator = weights.sum()
    if denominator <= 0:
        return 0.0, False
    optimizer.zero_grad(set_to_none=True)
    try:
        denom_cuda = denominator.to(device)
        total_loss = torch.zeros((), device=device)
        for sub in indices.split(microbatch):
            labels = batches.labels[sub].to(device)
            weight = batches.weight[sub].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*batches.inputs(sub, device, normalizer))
            loss = marginal_loss(logits, labels, weight, denom_cuda)
            loss.backward()
            total_loss += loss.detach()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        return float(total_loss.item()), True
    except torch.cuda.OutOfMemoryError:
        optimizer.zero_grad(set_to_none=True)
        raise


def train_seed(config, config_sha, batches, normalization, device, run, seed, smoke):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start_utc, start_time = utc(), time.perf_counter()
    model = CausalTransformer(config["window"], config["hmm_sigma_px"], config["unknown_logit"]).to(device)
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"], foreach=False)
    normalizer = torch.tensor(normalization, dtype=torch.float32, device=device)
    epochs, effective = (1, 4) if smoke else (config["epochs"], config["effective_batch"])
    microbatch = min(config["maximum_microbatch"], effective)
    order_rng = torch.Generator().manual_seed(seed)
    count = min(4, len(batches.sensor)) if smoke else len(batches.sensor)
    global_steps, oom_count, epoch_records = 0, 0, []
    checkpoint = run / f"seed-{seed}.pt"
    log("training_start", seed=seed, utc_start=start_utc, epochs=epochs, windows=count)
    for epoch in range(epochs):
        started = time.perf_counter()
        order = torch.randperm(count, generator=order_rng)
        running_loss = []
        for indices in order.split(effective):
            while True:
                oom = False
                try:
                    loss, has_gradients = train_pass(model, optimizer, batches, indices, normalizer,
                                                     device, microbatch, config["gradient_clip"])
                except torch.cuda.OutOfMemoryError:
                    if microbatch == 1:
                        raise
                    oom = True
                if not oom:
                    break
                # Retry the entire effective batch; no optimizer mutation has taken place.
                microbatch = max(1, microbatch // 2)
                oom_count += 1
                gc.collect()
                torch.cuda.empty_cache()
                log("oom_retried", seed=seed, microbatch=microbatch, completed_updates=global_steps)
            if has_gradients:
                # Optimizer OOM is a hard failure because a partially applied step cannot be replayed safely.
                optimizer.step()
                running_loss.append(loss)
                global_steps += 1
        if not running_loss:
            raise RuntimeError("No optimizer updates in epoch")
        torch.cuda.synchronize(device)
        info = {"epoch": epoch + 1, "updates": len(running_loss), "mean_minibatch_loss": float(np.mean(running_loss)),
                "wall_seconds": time.perf_counter() - started, "microbatch": microbatch}
        epoch_records.append(info)
        log("epoch_complete", seed=seed, **info)
        atomic_checkpoint(checkpoint, {"weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "epoch": epoch + 1, "seed": seed, "config_sha256": config_sha,
                                       "normalization": normalization, "microbatch": microbatch})

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not all(torch.equal(weight.detach().cpu(), state["weights"][name])
               for name, weight in model.state_dict().items()):
        raise RuntimeError("Reloaded checkpoint does not match trained weights")
    weight_delta = sum(float((value - initial[name]).abs().sum()) for name, value in state["weights"].items())
    if not math.isfinite(weight_delta) or weight_delta <= 0:
        raise RuntimeError("Training did not produce finite weight changes")
    reloaded = CausalTransformer(config["window"], config["hmm_sigma_px"], config["unknown_logit"]).to(device).eval()
    reloaded.load_state_dict(state["weights"])
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        inputs = batches.inputs(torch.arange(4), device, normalizer)
        torch.testing.assert_close(model(*inputs), reloaded(*inputs), rtol=0, atol=0)
    torch.cuda.synchronize(device)
    record = {
        "seed": seed, "cuda_start_utc": start_utc, "cuda_end_utc": utc(),
        "wall_seconds": time.perf_counter() - start_time,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint),
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "weight_delta_l1": weight_delta, "checkpoint_reload_logits_exact": True,
        "optimizer_steps": global_steps, "oom_retries": oom_count, "epochs": epoch_records,
        "supervised_presentations": int(batches.labels[:count].any(-1).sum()) * epochs,
        "supervised_presentations_per_epoch": int(batches.labels[:count].any(-1).sum()),
        "windows_per_epoch": count,
    }
    write(run / f"training-seed-{seed}.json", record)
    log("training_end", **record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False, parents=True)
    config = read(args.config)
    if config["window"] != 32:
        raise ValueError("Unexpected context contract")
    frozen = args.out / "config-before-results.json"
    frozen.write_bytes(args.config.read_bytes())
    sha = digest(frozen)
    log("preparation_start", mode="smoke" if args.smoke else "full", config_sha256=sha)
    layouts = load_layouts(args.payload)
    captures = load_captures(args.payload, "train", layouts, config["gap_reset_ms"])
    batches = make_batches(captures, layouts, config["window"], training=True)
    all_sensors = np.asarray([row.sensor for row in captures])
    normalization = [all_sensors.mean(axis=0).tolist(), all_sensors.std(axis=0).clip(min=1e-6).tolist()]
    valid_train = sum(row.valid for row in captures)
    supervised = int(batches.labels.any(-1).sum())
    stats = {"requested": 160422, "eligible": 151480, "supported": 151255,
             "unsupported": 225, "missing_reference": 8942, "webcam_valid": valid_train,
             "supervised_has_webcam_and_is_representable": supervised}
    log("data_ready", **stats)
    del captures
    cuda_start = utc()
    device = enable_cuda()
    platform = {"device": str(device), "gpu": torch.cuda.get_device_name(device),
                "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                "python": sys.version.split()[0], "numpy": np.__version__,
                "precision": config["precision"], "deterministic_algorithms": True}
    log("cuda_start", cuda_start_utc=cuda_start, **platform)
    seeds = config["seeds"][:1] if args.smoke else config["seeds"]
    runs = [train_seed(config, sha, batches, normalization, device, args.out, seed, args.smoke)
            for seed in seeds]
    write(args.out / "training.json", {
        "mode": "synthetic protocol smoke on first four real training windows" if args.smoke else "full",
        "cuda_start_utc": cuda_start, "cuda_end_utc": utc(), "platform": platform, "counts": stats,
        "config_sha256": sha, "command": sys.argv, "runs": runs, "validation_read": False,
        "test_read": False, "model_implementation_sha256": digest(Path(__file__)),
        "training_input_sha256": {name: sha for name, sha in PAYLOAD_HASHES.items() if not name.startswith("validation/")},
    })


if __name__ == "__main__":
    main()
