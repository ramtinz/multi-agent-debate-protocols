import argparse
import csv
import json
import itertools
import math
import statistics
from collections import defaultdict
from pathlib import Path
import random


def compute_actual_12m_changes(data_path: Path):
    rows = list(csv.DictReader(data_path.open("r", encoding="utf-8", newline="")))
    rates = [float(r["Inflation Rate (%)"]) for r in rows]
    return {i: rates[i + 12] - rates[i] for i in range(len(rates) - 12)}


def compute_directional_accuracy_for_run(run_dir: Path, actual_changes: dict[int, float]):
    trace_path = run_dir / "trace_entries.csv"
    if not trace_path.exists():
        return {}

    with trace_path.open("r", encoding="utf-8", newline="") as f:
        trace_rows = list(csv.DictReader(f))

    max_round = {}
    grouped_impacts = defaultdict(list)

    for row in trace_rows:
        key = (int(row["event_id"]), int(row["repeat"]), row["condition"])
        # delegated_subagent uses round=0 for isolation phase and round=1 for synthesis;
        # only the synthesis phase (round >= 1) counts as the final debate output.
        rnd = int(row["round"])
        if row["condition"] == "delegated_subagent" and rnd == 0:
            continue  # skip isolation-phase entries for ACC computation
        max_round[key] = max(max_round.get(key, 0), rnd)

    for row in trace_rows:
        key = (int(row["event_id"]), int(row["repeat"]), row["condition"])
        rnd = int(row["round"])
        if key not in max_round or rnd != max_round[key]:
            continue
        if str(row.get("is_silent", "False")).lower() == "true":
            continue
        impact_text = (row.get("impact") or "").strip()
        if not impact_text:
            continue
        try:
            grouped_impacts[key].append(float(impact_text))
        except ValueError:
            continue

    out = {}
    for (event_id, repeat, condition), vals in grouped_impacts.items():
        if event_id not in actual_changes or not vals:
            continue
        pred = statistics.fmean(vals)
        actual = actual_changes[event_id]
        pred_sign = 1 if pred > 0 else (-1 if pred < 0 else 0)
        actual_sign = 1 if actual > 0 else (-1 if actual < 0 else 0)
        acc = 1.0 if pred_sign == actual_sign and pred_sign != 0 and actual_sign != 0 else 0.0
        out[(event_id, repeat, condition)] = acc
    return out


def bootstrap_ci(values, n_boot=3000, alpha=0.05, seed=123):
    if not values:
        return (None, None)
    rng = random.Random(seed)
    boots = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.fmean(sample))
    boots.sort()
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[int((1 - alpha / 2) * len(boots)) - 1]
    return lo, hi


def permutation_paired_test(x, y, n_perm=15000, seed=42):
    if len(x) != len(y) or len(x) == 0:
        return None
    diffs = [a - b for a, b in zip(x, y)]
    obs = abs(statistics.fmean(diffs))
    rng = random.Random(seed)
    count = 0
    for _ in range(n_perm):
        signed = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(statistics.fmean(signed)) >= obs:
            count += 1
    return (count + 1) / (n_perm + 1)


def cohens_d_paired(x, y):
    diffs = [a - b for a, b in zip(x, y)]
    if len(diffs) < 2:
        return None
    sd = statistics.stdev(diffs)
    if sd < 1e-9:
        return 0.0
    return statistics.fmean(diffs) / sd


def holm_bonferroni_adjust(p_values):
    """Holm-Bonferroni adjusted p-values.

    Accepts a list where entries can be floats or None. Returns a same-length list
    with adjusted p-values (None preserved).
    """
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out = [None] * len(p_values)
    if m == 0:
        return out

    indexed.sort(key=lambda t: t[1])
    prev = 0.0
    for rank, (i, p) in enumerate(indexed):
        adj = (m - rank) * p
        if adj < prev:
            adj = prev
        prev = adj
        out[i] = min(1.0, adj)
    return out


def clamp01(x):
    return max(0.0, min(1.0, x))


def compute_entropy_weights(rows, metric_names):
    """Objective data-driven weights via entropy-weight method (EWM).

    Inputs are expected on [0,1]. Higher dispersion => higher information utility => higher weight.
    """
    if not rows or not metric_names:
        return {m: 1.0 / len(metric_names) for m in metric_names} if metric_names else {}

    n = len(rows)
    if n <= 1:
        return {m: 1.0 / len(metric_names) for m in metric_names}

    k = 1.0 / math.log(n)
    diversities = {}

    for m in metric_names:
        col = [clamp01(float(r[m])) for r in rows]
        s = sum(col)
        if s <= 1e-12:
            p = [1.0 / n] * n
        else:
            p = [v / s for v in col]

        entropy = -k * sum((pi * math.log(pi)) for pi in p if pi > 1e-12)
        entropy = clamp01(entropy)
        diversities[m] = 1.0 - entropy

    d_sum = sum(diversities.values())
    if d_sum <= 1e-12:
        return {m: 1.0 / len(metric_names) for m in metric_names}

    return {m: diversities[m] / d_sum for m in metric_names}


def main():
    parser = argparse.ArgumentParser(description="Aggregate multiple RQ1 run folders")
    parser.add_argument("--runs-root", default="outputs", help="Root folder containing rq1_* subfolders")
    parser.add_argument("--run-prefix", default="rq1_20260310_", help="Prefix filter for run folders")
    parser.add_argument("--out", default="outputs/rq1_aggregate_20260310.json", help="Output JSON path")
    parser.add_argument("--data", default="data.csv", help="Dataset CSV used to derive realized 12-month changes for ACC")
    parser.add_argument("--min-rows-per-run", type=int, default=0, help="Only include run folders with at least this many metric rows")
    args = parser.parse_args()

    root = Path(args.runs_root)
    actual_changes = compute_actual_12m_changes(Path(args.data))
    run_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith(args.run_prefix)])

    all_rows = []
    included_runs = []
    for rd in run_dirs:
        metrics = rd / "metrics_by_run.csv"
        if metrics.exists():
            acc_map = compute_directional_accuracy_for_run(rd, actual_changes)
            with metrics.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
                if len(rows) < args.min_rows_per_run:
                    continue
                for r in rows:
                    r["run_id"] = rd.name
                    acc_key = (int(r["event_id"]), int(r["repeat"]), r["condition"])
                    r["directional_accuracy"] = "" if acc_key not in acc_map else str(acc_map[acc_key])
                all_rows.extend(rows)
                included_runs.append(rd.name)

    if not all_rows:
        raise SystemExit("No metrics_by_run.csv files found for selected prefix")

    # --- Backwards-compatibility migration for pre-normalisation runs ---
    for r in all_rows:
        # impact_std_final_round → impact_convergence = max(0, 1 − min(1, σ))
        if "impact_std_final_round" in r and "impact_convergence" not in r:
            std_val = float(r["impact_std_final_round"])
            r["impact_convergence"] = str(max(0.0, 1.0 - min(1.0, std_val)))
        # quality_mean → quality_norm = (q + 0.5) / 7.5
        if "quality_mean" in r and "quality_norm" not in r:
            q_val = float(r["quality_mean"])
            r["quality_norm"] = str(max(0.0, min(1.0, (q_val + 0.5) / 7.5)))
        # Fill optional metrics absent in legacy runs
        for opt in ("consensus_formation", "persuasion_success"):
            if opt not in r:
                r[opt] = "0.0"
        # New telemetry columns (zero-fill for legacy runs)
        for tc in (
            "gen_calls", "gen_tokens_total", "gen_latency_ms_total",
            "judge_calls", "judge_tokens_total", "judge_latency_ms_total",
            "total_calls", "total_tokens", "total_latency_ms",
        ):
            if tc not in r:
                r[tc] = "0"
        # New ablation / protocol columns (empty-fill for legacy runs)
        for col in ("router_selected_protocol", "ablation_no_judge_reranking",
                    "ablation_random_silencing", "identity_masked"):
            if col not in r:
                r[col] = ""
    # -------------------------------------------------------------------

    metric_names = [
        "directional_accuracy",
        "engagement_rate_required",
        "peer_reference_rate",
        "argument_diversity",
        "impact_convergence",
        "quality_norm",
        "fuzzy_quality_index",
        "consensus_formation",
        "persuasion_success",
    ]
    telemetry_cols = [
        "gen_calls", "gen_tokens_total", "gen_latency_ms_total",
        "judge_calls", "judge_tokens_total", "judge_latency_ms_total",
        "total_calls", "total_tokens", "total_latency_ms",
    ]

    # Keep only rows containing all core metrics (skip truly legacy/incomplete schemas)
    core_required = {
        "condition", "event_id", "repeat", "run_id",
        "engagement_rate_required", "peer_reference_rate", "argument_diversity",
        "fuzzy_quality_index", "impact_convergence", "quality_norm",
    }
    filtered_rows = [r for r in all_rows if core_required.issubset(set(r.keys()))]
    if not filtered_rows:
        raise SystemExit("No rows match the required metric schema; rerun recent experiments first.")
    all_rows = filtered_rows

    by_condition = defaultdict(list)
    for r in all_rows:
        by_condition[r["condition"]].append(r)

    # Data-driven composite quality metric (Entropy-Weighted Quality Index, EWQI)
    # Uses only monotonic, interpretable [0,1] benefit metrics.
    ewqi_components = [
        "engagement_rate_required",
        "peer_reference_rate",
        "impact_convergence",
        "consensus_formation",
        "persuasion_success",
    ]
    ewqi_weights = compute_entropy_weights(all_rows, ewqi_components)
    for r in all_rows:
        r["entropy_quality_index"] = sum(
            ewqi_weights[m] * clamp01(float(r[m])) for m in ewqi_components
        )

    final_runs = sorted({r["run_id"] for r in all_rows})

    out = {
        "n_runs": len(final_runs),
        "included_runs": final_runs,
        "n_rows": len(all_rows),
        "entropy_quality_index": {
            "components": ewqi_components,
            "weights": ewqi_weights,
        },
        "conditions": {},
        "paired_tests": {},
        "telemetry_by_condition": {},
        "router_routing_distribution": {},
    }

    metric_names.append("entropy_quality_index")

    for cond, rows in by_condition.items():
        out["conditions"][cond] = {}
        for m in metric_names:
            vals = [float(x[m]) for x in rows if str(x.get(m, "")).strip() != ""]
            if not vals:
                out["conditions"][cond][m] = {
                    "n": 0,
                    "mean": None,
                    "std": None,
                    "ci95_low": None,
                    "ci95_high": None,
                }
                continue
            lo, hi = bootstrap_ci(vals)
            out["conditions"][cond][m] = {
                "n": len(vals),
                "mean": statistics.fmean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
            }

    # Telemetry aggregation per condition
    for cond, rows in by_condition.items():
        out["telemetry_by_condition"][cond] = {}
        for tc in telemetry_cols:
            vals = [float(x.get(tc, 0) or 0) for x in rows]
            out["telemetry_by_condition"][cond][tc] = {
                "n": len(vals),
                "mean": statistics.fmean(vals) if vals else 0.0,
                "total": sum(vals),
            }

    # Router routing distribution: which sub-protocol was selected and how often
    router_rows = by_condition.get("router_cross_round", [])
    if router_rows:
        routing_counts: dict[str, int] = defaultdict(int)
        for r in router_rows:
            proto = r.get("router_selected_protocol", "").strip()
            if proto:
                routing_counts[proto] += 1
        total_routed = sum(routing_counts.values())
        out["router_routing_distribution"] = {
            proto: {"count": cnt, "fraction": cnt / total_routed}
            for proto, cnt in sorted(routing_counts.items())
        }

    # Pair by (run_id, event_id, repeat)
    idx = defaultdict(dict)
    for r in all_rows:
        key = (r["run_id"], r["event_id"], r["repeat"])
        idx[key][r["condition"]] = r

    core_conditions = ["within_round", "cross_round", "rank_adaptive_cross_round"]
    extra_conditions = [c for c in by_condition if c not in core_conditions]

    preferred_order = core_conditions + ["no_interaction"] + [c for c in extra_conditions if c != "no_interaction"]
    present_conditions = [c for c in preferred_order if c in by_condition]
    pairs = list(itertools.combinations(present_conditions, 2))

    for a, b in pairs:
        k = f"{a}_vs_{b}"
        out["paired_tests"][k] = {}
        metric_order = []
        for m in metric_names:
            x, y = [], []
            for _, cm in idx.items():
                if a in cm and b in cm:
                    xa = str(cm[a].get(m, "")).strip()
                    yb = str(cm[b].get(m, "")).strip()
                    if xa == "" or yb == "":
                        continue
                    x.append(float(xa))
                    y.append(float(yb))
            p = permutation_paired_test(x, y)
            d = cohens_d_paired(x, y)
            out["paired_tests"][k][m] = {
                "n_pairs": len(x),
                "mean_diff": statistics.fmean([i - j for i, j in zip(x, y)]) if x else None,
                "p_value_perm_two_sided": p,
                "cohens_d_paired": d,
            }
            metric_order.append(m)

        raw_ps = [out["paired_tests"][k][m]["p_value_perm_two_sided"] for m in metric_order]
        holm_ps = holm_bonferroni_adjust(raw_ps)
        for m, p_adj in zip(metric_order, holm_ps):
            out["paired_tests"][k][m]["p_value_holm_within_comparison"] = p_adj
            out["paired_tests"][k][m]["significant_holm_0_05"] = (p_adj is not None and p_adj < 0.05)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
