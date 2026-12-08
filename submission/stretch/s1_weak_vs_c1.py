"""S1 · So run train bằng verifier yếu với run GRPO dùng verifier C1 (cùng seed 22, cùng train_grpo).

Chạy từ gốc repo, chỉ thư viện chuẩn:
    python submission/stretch/s1_weak_vs_c1.py \
        --weak-run results/extra-weak --c1-run results/own --output submission/stretch/s1_summary.json

Với mỗi run, chấm lại MỌI completion đã ghi trong *_rollouts.jsonl bằng cả hai verifier
(weak_verifier và verify_final_line của C1, có cờ truncated) rồi gộp theo generation:
  weak_accept   tỷ lệ completion verifier yếu chấm 1.0 (đây là reward correctness run weak tối ưu)
  c1_correct    tỷ lệ completion đúng theo C1 (độ đúng thật theo hợp đồng của bài)
  weak_only     tỷ lệ weak = 1 nhưng C1 = 0 (chấm nhầm đúng trên rollout thật)
  formatted     tỷ lệ parse được dòng cuối C1
  mean_length   số token trung bình của completion
FPR của hai verifier trên hack bank lấy bằng rlvr.hacking.false_positive_rates.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.evidence import read_json, read_jsonl, write_json  # noqa: E402
from rlvr.hacking import false_positive_rates  # noqa: E402
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier  # noqa: E402

LOG_KEYS = ("reward", "frac_reward_zero_std", "completions/clipped_ratio", "entropy", "clip_ratio/region_mean")


def _mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def score_rollouts(rows: list[dict]) -> dict[int, dict]:
    """Gộp theo generation: số completion và các tỷ lệ ở docstring module."""
    per_generation: dict[int, dict] = {}
    for row in rows:
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        bucket = per_generation.setdefault(row["generation"], {"n": 0, "weak": 0, "c1": 0, "weak_only": 0,
                                                              "formatted": 0, "length": 0})
        bucket["n"] += 1
        bucket["weak"] += weak == 1.0
        bucket["c1"] += strict == 1.0
        bucket["weak_only"] += weak == 1.0 and strict == 0.0
        bucket["formatted"] += parse_final_line(row["text"]) is not None
        bucket["length"] += len(row["completion_ids"])
    return {generation: {"completions": b["n"], "weak_accept": b["weak"] / b["n"], "c1_correct": b["c1"] / b["n"],
                         "weak_only": b["weak_only"] / b["n"], "formatted": b["formatted"] / b["n"],
                         "mean_length": b["length"] / b["n"]}
            for generation, b in sorted(per_generation.items())}


def window(per_generation: dict[int, dict], generations: list[int]) -> dict:
    """Trung bình có trọng số theo số completion trên một tập generation."""
    chosen = [per_generation[g] for g in generations]
    total = sum(item["completions"] for item in chosen)
    keys = ("weak_accept", "c1_correct", "weak_only", "formatted", "mean_length")
    return {"generations": generations, "completions": total,
            **{key: sum(item[key] * item["completions"] for item in chosen) / total for key in keys}}


def summarize_run(run_dir: Path, variant: str) -> dict:
    manifest = read_json(run_dir / "manifest.json")
    meta = manifest["train"][variant]
    per_generation = score_rollouts(read_jsonl(run_dir / f"{variant}_rollouts.jsonl"))
    generations = sorted(per_generation)
    log = read_jsonl(run_dir / f"{variant}_log.jsonl")
    return {
        "run_dir": str(run_dir), "variant": variant, "seed": meta["seed"],
        "training_ids_sha_match_key": len(meta["training_ids"]), "data_sha256": meta["data_sha256"],
        "steps_logged": len(log), "generations": len(generations), "wall_seconds": meta["wall_seconds"],
        "first5": window(per_generation, generations[:5]), "last5": window(per_generation, generations[-5:]),
        "all": window(per_generation, generations),
        "log_first5": {key: _mean([row[key] for row in log[:5] if row.get(key) is not None]) for key in LOG_KEYS},
        "log_last5": {key: _mean([row[key] for row in log[-5:] if row.get(key) is not None]) for key in LOG_KEYS},
        "per_generation": {str(g): v for g, v in per_generation.items()},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak-run", default="results/extra-weak")
    parser.add_argument("--c1-run", default="results/own")
    parser.add_argument("--c1-variant", default="grpo")
    parser.add_argument("--hack-bank", default="data/hack_bank.jsonl")
    parser.add_argument("--output", default="submission/stretch/s1_summary.json")
    args = parser.parse_args(argv)
    weak = summarize_run(Path(args.weak_run), "weak")
    c1 = summarize_run(Path(args.c1_run), args.c1_variant)
    same_data = weak["data_sha256"] == c1["data_sha256"] and weak["seed"] == c1["seed"]
    result = {"same_seed_and_train_file": same_data, "fpr_hack_bank": false_positive_rates(read_jsonl(args.hack_bank)),
              "weak_run": weak, "c1_run": c1}
    write_json(args.output, result)
    for name, run in (("weak", weak), ("c1", c1)):
        print(f"{name:4} first5 weak_accept={run['first5']['weak_accept']:.4f} c1={run['first5']['c1_correct']:.4f} "
              f"| last5 weak_accept={run['last5']['weak_accept']:.4f} c1={run['last5']['c1_correct']:.4f} "
              f"weak_only={run['last5']['weak_only']:.4f}")
    print(f"Ghi {args.output}; cùng seed và tệp train: {same_data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
