"""Fresh, resumable CUDA extraction of GPT-2 surprisal and predictive entropy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
import gc
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd

from prepare_text_ablation_5090 import atomic_json, checked_hash, sha256


@dataclass(frozen=True)
class Window:
    ordinal: int
    document_index: int
    first_token: int
    tokens: list[int]
    positions: list[int]
    targets: list[int]


def split_windows(tokens: list[int], bos: int, cap: int, overlap: int, document_index: int, ordinal: int) -> list[Window]:
    """Emit each target once; predictor index always precedes its target."""
    sequence = [bos, *tokens]
    windows = []
    first = 1
    while first < len(sequence):
        left = max(0, first - overlap)
        last = min(left + cap, len(sequence) - 1)
        windows.append(Window(ordinal + len(windows), document_index, first - 1,
                              sequence[left:last], list(range(first - left - 1, last - left)), sequence[first:last + 1]))
        first = last + 1
    return windows


def score_batch(model, windows: list[Window], pad: int, torch, vocab_chunk: int, amp: bool) -> np.ndarray:
    width = max(len(window.tokens) for window in windows)
    input_ids = torch.tensor([window.tokens + [pad] * (width - len(window.tokens)) for window in windows], device="cuda")
    lengths = torch.tensor([len(window.tokens) for window in windows], device="cuda")
    mask = torch.arange(width, device="cuda").unsqueeze(0) < lengths.unsqueeze(1)
    row_ids = torch.tensor([index for index, window in enumerate(windows) for _ in window.positions], device="cuda")
    positions = torch.tensor([position for window in windows for position in window.positions], device="cuda")
    targets = torch.tensor([target for window in windows for target in window.targets], device="cuda")
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            hidden = model.transformer(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
        hidden = hidden[row_ids, positions].float()
        moments = []
        for offset in range(0, len(targets), vocab_chunk):
            chunk = slice(offset, offset + vocab_chunk)
            log_prob = torch.log_softmax(model.lm_head(hidden[chunk]).float(), dim=-1)
            surprisal = -log_prob.gather(1, targets[chunk][:, None]).squeeze(1)
            entropy = -(log_prob.exp() * log_prob).sum(-1)
            moments.append(torch.stack([surprisal, entropy], dim=1))
        return torch.cat(moments).cpu().numpy()


def adaptive_score(model, windows, pad, torch, vocab_chunk, amp, retries) -> np.ndarray:
    try:
        return score_batch(model, windows, pad, torch, vocab_chunk, amp)
    except torch.cuda.OutOfMemoryError:
        if len(windows) == 1 and vocab_chunk == 1:
            raise
    event = {"batch_size": len(windows), "vocab_logits_chunk": vocab_chunk,
             "max_input_tokens": max(len(window.tokens) for window in windows)}
    retries.append(event)
    print(f"[CUDA OOM] reducing window batch or vocab chunk: {event}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    if len(windows) == 1:
        return adaptive_score(model, windows, pad, torch, max(1, vocab_chunk // 2), amp, retries)
    middle = len(windows) // 2
    return np.concatenate([adaptive_score(model, part, pad, torch, vocab_chunk, amp, retries)
                           for part in (windows[:middle], windows[middle:])])


def causal_smoke(model, tokenizer, torch, vocab_chunk: int, amp: bool) -> dict:
    bos = tokenizer.bos_token_id
    a = tokenizer(["common", "words", "here"], is_split_into_words=True, add_special_tokens=False).input_ids
    b = tokenizer(["common", "terms", "might", "differ", "greatly"], is_split_into_words=True, add_special_tokens=False).input_ids
    assert a[0] == b[0] and a[1] != b[1]
    left = split_windows(a, bos, 64, 16, 0, 0)[0]
    right = split_windows(b, bos, 64, 16, 1, 1)[0]
    both = score_batch(model, [left, right], bos, torch, vocab_chunk, amp)
    alone = score_batch(model, [left], bos, torch, vocab_chunk, amp)
    pad_delta = float(np.max(np.abs(both[:len(a)] - alone)))
    future_delta = float(np.max(np.abs(both[0] - both[len(a)])))
    entropy_before_changed_target = float(abs(both[1, 1] - both[len(a) + 1, 1]))
    padding_tolerance = 0.05 if amp else 0.002
    if pad_delta > padding_tolerance or max(future_delta, entropy_before_changed_target) > 0.002:
        raise AssertionError("causal-prefix or right-padding GPU test failed")
    fake = split_windows(list(range(40)), bos, 12, 4, 0, 0)
    if [target for window in fake for target in window.targets] != list(range(40)):
        raise AssertionError("window planning lost or duplicated targets")
    return {"right_padding_max_delta": pad_delta, "same_prefix_future_change_delta": future_delta,
            "entropy_before_changed_current_token_delta": entropy_before_changed_target,
            "forced_sliding_window_token_count": 40, "prefix_tolerance_nats": 0.002,
            "padding_tolerance_nats": padding_tolerance}


def build_jobs(items, tokenizer, cap: int, overlap: int) -> tuple[list[Window], list[list[int | None]], list[int]]:
    windows = []
    word_ids_by_document = []
    tokens_per_document = []
    for index, (_, group) in enumerate(items.groupby("document", sort=True)):
        display_words = group["word"].tolist()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Token indices sequence length is longer.*")
            encoded = tokenizer(display_words, is_split_into_words=True, add_special_tokens=False, verbose=False)
        tokens = encoded.input_ids
        word_ids = encoded.word_ids()
        if not tokens or set(word_ids) != set(range(len(display_words))):
            raise ValueError(f"document ordinal {index} has incomplete alignment")
        windows.extend(split_windows(tokens, tokenizer.bos_token_id, cap, overlap, index, len(windows)))
        word_ids_by_document.append(word_ids)
        tokens_per_document.append(len(tokens))
    return sorted(windows, key=lambda window: (len(window.tokens), window.ordinal)), word_ids_by_document, tokens_per_document


def extract_corpus(run_dir, prepared_dir, slug, prepared, model, tokenizer, torch, args, model_provenance):
    info = prepared["corpora"][slug]
    items_file = prepared_dir / info["items_file"]
    checked_hash(items_file, info["items_sha256"])
    items = pd.read_csv(items_file, keep_default_na=False, dtype={"document": str, "text": str, "word": str})
    cap = model.config.n_positions
    if not 1 <= args.overlap < cap:
        raise ValueError("left context overlap must be between 1 and the GPT-2 position cap")
    jobs, word_ids, token_counts = build_jobs(items, tokenizer, cap, args.overlap)
    checkpoint = run_dir / "checkpoints" / slug
    checkpoint.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": 1, "input_sha256": info["items_sha256"], "model": model_provenance,
        "extractor_sha256": sha256(Path(__file__)), "window_capacity": cap, "left_context_on_window_restart": args.overlap,
        "configured_window_batch": args.batch_size, "configured_logits_chunk": args.logits_chunk,
        "windows": len(jobs), "tokens": sum(token_counts), "compute_precision": args.precision,
        "seed": args.seed, "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    identity_path = checkpoint / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"{slug} checkpoint identity changed; use a new run directory")
    else:
        atomic_json(identity_path, identity)
    data = [np.full((count, 2), np.nan, dtype=np.float32) for count in token_counts]
    retries = []
    blocks_reused = 0
    block_seconds = 0.0
    peaks_allocated = []
    peaks_reserved = []
    for block_index, offset in enumerate(range(0, len(jobs), args.batch_size)):
        windows = jobs[offset:offset + args.batch_size]
        path = checkpoint / f"block-{block_index:04}.npz"
        expected_size = sum(len(window.targets) for window in windows)
        ordinals = np.array([window.ordinal for window in windows])
        if path.exists():
            blocks_reused += 1
        else:
            torch.cuda.reset_peak_memory_stats()
            block_retries = []
            block_start = time.perf_counter()
            values = adaptive_score(model, windows, tokenizer.bos_token_id, torch, args.logits_chunk,
                                    args.precision == "bfloat16", block_retries)
            torch.cuda.synchronize()
            if values.shape != (expected_size, 2) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"{slug} GPU values invalid in block {block_index}")
            with path.with_name(path.name + ".tmp").open("wb") as stream:
                np.savez(stream, values=values, ordinals=ordinals,
                         elapsed=time.perf_counter() - block_start,
                         allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                         retries=json.dumps(block_retries))
            path.with_name(path.name + ".tmp").replace(path)
        with np.load(path, allow_pickle=False) as block:
            values = block["values"]
            if not np.array_equal(block["ordinals"], ordinals) or values.shape != (expected_size, 2):
                raise ValueError(f"{slug} checkpoint block {block_index} disagrees with window plan")
            block_seconds += float(block["elapsed"])
            peaks_allocated.append(int(block["allocated"]))
            peaks_reserved.append(int(block["reserved"]))
            retries.extend(json.loads(str(block["retries"])))
        cursor = 0
        for window in windows:
            size = len(window.targets)
            data[window.document_index][window.first_token:window.first_token + size] = values[cursor:cursor + size]
            cursor += size
        if block_index % 10 == 0 or offset + len(windows) == len(jobs):
            print(f"[{slug}] CUDA windows {offset + len(windows)}/{len(jobs)}, checkpoints reused {blocks_reused}", flush=True)
    features = []
    for document_values, ids in zip(data, word_ids, strict=True):
        if not np.isfinite(document_values).all() or np.any(document_values < 0):
            raise ValueError("unscored or invalid token after checkpoint assembly")
        ids = np.array(ids, dtype=int)
        counts = np.bincount(ids)
        first = np.concatenate(([True], ids[1:] != ids[:-1]))
        features.append(pd.DataFrame({"subtoken_count": counts,
                                      "surprisal_nats": np.bincount(ids, weights=document_values[:, 0]),
                                      "entropy_nats": document_values[first, 1]}))
    frame = pd.concat(features, ignore_index=True)
    frame = pd.concat([items[["document", "item"]], frame], axis=1)
    features_path = run_dir / f"{slug}_gpt2_features.csv.gz"
    temp = features_path.with_name(features_path.name + ".tmp")
    frame.to_csv(temp, index=False, compression={"method": "gzip", "mtime": 0})
    temp.replace(features_path)
    return {
        **identity, "feature_file": features_path.name, "feature_sha256": sha256(features_path),
        "documents": len(token_counts), "items": len(items), "max_document_tokens": max(token_counts),
        "documents_requiring_sliding_windows": int(sum(count > cap for count in token_counts)),
        "blocks_reused_this_invocation": blocks_reused, "blocks_total": len(peaks_allocated),
        "peak_allocated_bytes": max(peaks_allocated), "peak_reserved_bytes": max(peaks_reserved),
        "completed_block_wall_seconds_including_all_invocations": block_seconds, "oom_retries": retries,
    }


def main() -> None:
    start = time.perf_counter()
    started_at = datetime.now(UTC)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--logits-chunk", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if min(args.batch_size, args.logits_chunk) < 1:
        raise ValueError("batch size and vocab logits chunk must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoTokenizer, GPT2LMHeadModel

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("expected an accessible CUDA Blackwell GPU; no CPU fallback")
    amp = args.precision == "bfloat16"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("requested BF16 autocast is unavailable on CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
    provenance = {"id": "gpt2", "revision": args.snapshot.name,
                  "sha256": {name: sha256(args.snapshot / name) for name in files}}
    native_gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                         "--format=csv,noheader"], text=True).strip()
    print(f"[CUDA preflight] {native_gpu}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    import_done = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, use_fast=True, add_prefix_space=True)
    model = GPT2LMHeadModel.from_pretrained(args.snapshot, local_files_only=True, use_safetensors=True,
                                            dtype=torch.float32, attn_implementation="sdpa").eval().to("cuda")
    load_done = time.perf_counter()
    smoke = causal_smoke(model, tokenizer, torch, args.logits_chunk, amp)
    print(f"[CUDA causality smoke] {smoke}", flush=True)
    prepared_dir = args.prepared_dir or args.run_dir
    prepared = json.loads((prepared_dir / "prepared.json").read_text(encoding="utf-8"))
    receipt = {
        "utc_started": started_at.isoformat(), "argv": sys.argv, "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "gpu": torch.cuda.get_device_name(), "nvidia_smi_preflight": native_gpu,
        "pytorch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "attention": model.config._attn_implementation, "compute_precision": args.precision,
        "determinism": {"seed_python_numpy_torch_cuda": args.seed,
                        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                        "python_hash_seed": os.environ.get("PYTHONHASHSEED")},
        "precision": {"transformer_autocast": "bfloat16" if amp else None, "weights": "float32",
                      "lm_head": "float32", "log_softmax_and_entropy": "float32", "tf32": False},
        "offline_only": True, "snapshot": str(args.snapshot), "model": provenance, "causal_smoke": smoke,
        "startup_and_fingerprints_wall_seconds": import_done - start, "model_load_wall_seconds": load_done - import_done,
        "corpora": {},
    }
    for slug in prepared["corpora"]:
        receipt["corpora"][slug] = extract_corpus(args.run_dir, prepared_dir, slug, prepared, model, tokenizer, torch, args, provenance)
    receipt.update(utc_completed=datetime.now(UTC).isoformat(), wall_seconds=time.perf_counter() - start)
    destination = args.run_dir / "gpu_extraction.json"
    if destination.exists():
        destination = args.run_dir / f"gpu_extraction_resume_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.json"
    atomic_json(destination, receipt)
    print(f"[CUDA complete] {receipt['wall_seconds']:.2f}s → {destination}", flush=True)


if __name__ == "__main__":
    main()
