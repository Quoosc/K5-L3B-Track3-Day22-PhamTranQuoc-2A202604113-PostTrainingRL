"""Generate dev completions for the online-sampling ablation using lab decoding."""

import time

import torch
from transformers import set_seed

from gpu.generation import batches, load_model
from gpu.preflight import inspect
from gpu.run import update_manifest
from rlvr.evidence import read_jsonl, sha256, validate_coverage, write_jsonl
from rlvr.prompting import DECODING


def main():
    from pathlib import Path

    directory = Path("results/abl_online")
    data = Path("results/data/dev.jsonl")
    settings = DECODING
    tasks = read_jsonl(data)
    name = "grpo_online"
    hardware = inspect("fp16")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    set_seed(settings["seed"])
    model, tokenizer = load_model("fp16", "adapters/abl_online/grpo")
    rows = list(batches(model, tokenizer, tasks, samples=settings["n"],
                        temperature=settings["temperature"], max_new_tokens=settings["max_new_tokens"],
                        batch_size=6, checkpoint=name, source="own", greedy=True))
    validate_coverage(rows, tasks, "own", checkpoints=(name,))
    output = directory / "dev.jsonl"
    pending = output.with_suffix(".tmp")
    write_jsonl(pending, rows)
    pending.replace(output)
    update_manifest(directory, [output], generate_entry=("dev", {
        "hardware": hardware, "data_sha256": sha256(data),
        "per_checkpoint_seconds": {name: time.monotonic() - started},
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "batch_size": 6,
    }))


if __name__ == "__main__":
    main()
