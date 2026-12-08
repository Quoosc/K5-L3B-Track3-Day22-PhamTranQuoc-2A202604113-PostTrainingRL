"""Replay the weak-reward comparison and online-sampling ablation."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from rlvr.evidence import load_manifest, read_jsonl, validate_coverage, verify_files
from rlvr.hacking import false_positive_rates
from rlvr.metrics import paired_bootstrap, summarize
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def rollout_summary(directory, variant):
    logs = read_jsonl(directory / f"{variant}_log.jsonl")
    rows = read_jsonl(directory / f"{variant}_rollouts.jsonl")
    if [row["step"] for row in logs] != list(range(1, 61)) or not rows:
        raise ValueError(f"Incomplete training evidence for {variant}")
    by_generation = defaultdict(list)
    negatives = weak_false_positives = weak_positives = formatted = strict_positives = 0
    for row in rows:
        text, answer = row["text"], row["answer"]
        correct = verify_final_line(text, answer, row["truncated"])
        format_ok = parse_final_line(text) is not None
        weak = weak_verifier(text, answer)
        by_generation[row["generation"]].append((correct, format_ok))
        negatives += correct == 0
        weak_false_positives += weak == 1 and correct == 0
        weak_positives += weak == 1
        strict_positives += correct == 1
        formatted += format_ok

    windows = {}
    for key, window in (("first5", logs[:5]), ("last5", logs[-5:])):
        steps = [row["step"] for row in window]
        window_samples = [sample for generation in sorted({row["generation"] for row in window})
                          for sample in by_generation[generation]]
        windows[key] = {
            "steps": steps,
            "logged_mean_reward": mean(row["reward"] for row in window),
            "distinct_rollouts": len(window_samples),
            "correct": int(sum(correct for correct, _ in window_samples)),
            "formatted": sum(format_ok for _, format_ok in window_samples),
        }
    return {
        "rollouts": len(rows), "format_ok": formatted, "strict_positives": strict_positives,
        "weak_positives": weak_positives, "strict_negatives": negatives,
        "weak_positives_on_strict_negatives": weak_false_positives, "windows": windows,
    }


def dev_comparison(own_dir, ablation_dir):
    tasks = read_jsonl("results/data/dev.jsonl")
    own = read_jsonl(own_dir / "dev.jsonl")
    ablation = read_jsonl(ablation_dir / "dev.jsonl")
    validate_coverage(ablation, tasks, "own", checkpoints=("grpo_online",))
    baseline = [row for row in own if row["checkpoint"] == "grpo"]
    validate_coverage(baseline, tasks, "own", checkpoints=("grpo",))
    scored = []
    per_id = {"grpo": defaultdict(float), "grpo_online": defaultdict(float)}
    families = {task["id"]: task["family"] for task in tasks}
    for row in baseline + ablation:
        correct = int(verify_final_line(row["text"], row["answer"], row["truncated"]))
        format_ok = parse_final_line(row["text"]) is not None
        scored.append(row | {"correct": correct, "formatted": format_ok})
        if not row["greedy"]:
            per_id[row["checkpoint"]][row["id"]] += correct / 4
    interval = paired_bootstrap(per_id["grpo_online"], per_id["grpo"], families)
    return {
        "ids": len(tasks),
        "checkpoints": summarize(scored),
        "online_minus_grpo_pass_at_1": dict(zip(("delta", "lo", "hi"), interval, strict=True)),
    }


def main():
    own_dir = Path("results/own")
    weak_dir = Path("results/extra-weak")
    ablation_dir = Path("results/abl_online")
    own, weak, ablation = (load_manifest("own", directory) for directory in
                           (own_dir, weak_dir, ablation_dir))
    base_meta = own["train"]["grpo"]
    weak_meta = weak["train"]["weak"]
    ablation_meta = ablation["train"]["grpo"]
    for run, adapter in ((base_meta, "grpo"), (weak_meta, "extra-weak/weak"),
                         (ablation_meta, "abl_online/grpo")):
        verify_files(Path("adapters") / adapter, run["adapter_files"])
        if any(run[key] != base_meta[key] for key in ("seed", "training_ids", "data_sha256", "revision")):
            raise ValueError("The runs must share the GRPO data, seed and base revision")
        invariant = set(base_meta["config"]) - {"output_dir", "reward_weights"}
        if any(run["config"].get(key) != base_meta["config"][key] for key in invariant):
            raise ValueError("The runs must share the GRPO trainer settings")
    if ablation_meta["config"]["reward_weights"] != base_meta["config"]["reward_weights"]:
        raise ValueError("Online-sampling ablation must preserve the GRPO reward weights")

    events = ablation_meta["dynamic_sampling"]
    generated = sum(event["groups_generated"] for event in events)
    kept = sum(len(event["kept"]) for event in events)
    filled = sum(len(event["filled"]) for event in events)
    results = {
        "s1": {
            "bank_fpr": false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
            "grpo": rollout_summary(own_dir, "grpo"),
            "weak": rollout_summary(weak_dir, "weak"),
        },
        "s2": {
            "batches": len(events),
            "groups_generated": generated,
            "groups_generated_after_first_round": sum(sum(event["round_groups"][1:]) for event in events),
            "groups_kept_with_signal": kept,
            "groups_filled_zero_std": filled,
            "groups_discarded": generated - kept - filled,
            "dev": dev_comparison(own_dir, ablation_dir),
        },
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
