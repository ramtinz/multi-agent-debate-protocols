import argparse
import json
import statistics
import sys
from pathlib import Path

# Ensure imports work when executed from the public-release repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rq1_quick_experiment import JUDGE_MODEL, judge_quality_score


def evaluate_pair(event_text: str, relevant_comment: str, irrelevant_comment: str, judge_model: str, judge_temperature: float):
    relevant_response = f"Analysis: {relevant_comment}\nImpact: +0.2%"
    irrelevant_response = f"Analysis: {irrelevant_comment}\nImpact: +0.2%"

    rel_score = judge_quality_score(
        response=relevant_response,
        event_text=event_text,
        philosopher_name="Validation Agent",
        judge_model=judge_model,
        judge_temperature=judge_temperature,
    )
    irr_score = judge_quality_score(
        response=irrelevant_response,
        event_text=event_text,
        philosopher_name="Validation Agent",
        judge_model=judge_model,
        judge_temperature=judge_temperature,
    )
    return rel_score, irr_score


def main():
    parser = argparse.ArgumentParser(description="Validate judge preference on relevant vs irrelevant comments")
    parser.add_argument(
        "--examples",
        default="experiments/judge_validation_examples.json",
        help="JSON file with {event, relevant_comment, irrelevant_comment} entries",
    )
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--judge-temperature", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=0.05, help="Minimum score gap to count as a strong correct judgment")
    parser.add_argument("--out", default="", help="Optional output JSON with per-event scores")
    args = parser.parse_args()

    examples_path = Path(args.examples)
    payload = json.loads(examples_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise SystemExit("Examples JSON must be a non-empty list")

    rows = []
    strict_correct = 0
    weak_correct = 0

    print(f"Judge model: {args.judge_model}")
    print(f"Examples: {len(payload)}")
    print("-" * 80)

    for i, ex in enumerate(payload, 1):
        event_text = ex["event"]
        relevant_comment = ex["relevant_comment"]
        irrelevant_comment = ex["irrelevant_comment"]

        rel_score, irr_score = evaluate_pair(
            event_text=event_text,
            relevant_comment=relevant_comment,
            irrelevant_comment=irrelevant_comment,
            judge_model=args.judge_model,
            judge_temperature=args.judge_temperature,
        )

        delta = rel_score - irr_score
        weak_ok = delta > 0.0
        strict_ok = delta >= args.margin
        weak_correct += int(weak_ok)
        strict_correct += int(strict_ok)

        row = {
            "index": i,
            "event": event_text,
            "relevant_score": rel_score,
            "irrelevant_score": irr_score,
            "delta": delta,
            "weak_correct": weak_ok,
            "strict_correct": strict_ok,
        }
        rows.append(row)

        print(f"[{i}] {event_text}")
        print(f"    relevant_score={rel_score:.3f}  irrelevant_score={irr_score:.3f}  delta={delta:+.3f}")
        print(f"    weak_correct={weak_ok}  strict_correct={strict_ok}")

    weak_acc = weak_correct / len(rows)
    strict_acc = strict_correct / len(rows)
    mean_delta = statistics.fmean([r["delta"] for r in rows])

    print("-" * 80)
    print(f"weak_pairwise_accuracy   : {weak_acc:.3f}")
    print(f"strict_pairwise_accuracy : {strict_acc:.3f} (margin={args.margin:.2f})")
    print(f"mean_delta (rel-irr)     : {mean_delta:+.3f}")

    if args.out:
        out = {
            "judge_model": args.judge_model,
            "judge_temperature": args.judge_temperature,
            "n_examples": len(rows),
            "margin": args.margin,
            "weak_pairwise_accuracy": weak_acc,
            "strict_pairwise_accuracy": strict_acc,
            "mean_delta": mean_delta,
            "rows": rows,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved report: {out_path}")


if __name__ == "__main__":
    main()
