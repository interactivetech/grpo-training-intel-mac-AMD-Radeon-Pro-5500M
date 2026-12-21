"""Offline regrading of saved predictions; no GPU or model needed."""
import json
from pathlib import Path
from .reward import score_completion, reward_score


def regrade(path, output_dir, mode="final_numeric"):
    path, output_dir = Path(path), Path(output_dir)
    destination = output_dir / "predictions.jsonl"
    if destination.resolve() == path.resolve():
        raise ValueError("Choose a new output directory; original predictions are immutable.")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No saved predictions.")
    old_correct = correct = fixed = lost = no_answer = canonical = canonical_correct = repeated = legacy = 0
    new_rows = []
    for row in rows:
        p = score_completion(row["completion"], row["ground_truth"], mode,
                             found_eos=row.get("found_eos"), truncated=row.get("truncated", False))
        old = bool(row.get("reward", 0))
        old_correct += old
        correct += p["correct"]
        fixed += not old and p["correct"]
        lost += old and not p["correct"]
        no_answer += p["extracted_answer"] is None
        canonical += p["canonical_format"]
        canonical_correct += p["canonical_format"] and p["correct"]
        repeated += p["marker_count"] > 1
        legacy += int(reward_score(row["completion"], row["ground_truth"], "legacy_final_numeric"))
        new_rows.append({**row, "original_reward": row.get("reward"), "original_extracted_answer": row.get("extracted_answer"),
                         **p, "strict_format_reward": reward_score(row["completion"], row["ground_truth"], "strict_after_hash")})
    n = len(rows)
    results = dict(source=str(path), reward_mode=mode, test_size=n, correct=correct,
                   original_correct=old_correct, gained=fixed, lost=lost, pass_at_1=correct/n,
                   no_answer_count=no_answer, canonical_format_count=canonical,
                   canonical_correct=canonical_correct, repeated_marker_count=repeated,
                   legacy_final_numeric_correct=legacy)
    with destination.open("w") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
