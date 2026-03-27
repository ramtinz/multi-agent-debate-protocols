import argparse
import json
from pathlib import Path


LABELS = {
    "within_round": "Within-round",
    "cross_round": "Cross-round",
    "rank_adaptive_cross_round": "Rank-adaptive cross-round",
    "router_cross_round": "Router",
    "delegated_subagent": "Delegated",
    "no_interaction": "No interaction",
    "directional_accuracy": "ACC (12m direction)",
    "engagement_rate_required": "Engagement rate",
    "peer_reference_rate": "Peer-reference rate",
    "argument_diversity": "Argument diversity",
    "impact_convergence": "Impact convergence",
    "quality_norm": "Normalised turn quality",
    "fuzzy_quality_index": "FDQI",
    "entropy_quality_index": "Entropy quality index (0–1)",
    "consensus_formation": "Consensus formation",
    "persuasion_success": "Persuasion success",
}

COLORS = {
    "within_round": "#4C78A8",
    "cross_round": "#F58518",
    "rank_adaptive_cross_round": "#54A24B",
    "router_cross_round": "#B279A2",
    "delegated_subagent": "#E45756",
    "no_interaction": "#B8B8B8",
}

PRIMARY_CONDS = [
    "within_round",
    "cross_round",
    "rank_adaptive_cross_round",
    "no_interaction",
]

ALL_CONDS = [
    "within_round",
    "cross_round",
    "rank_adaptive_cross_round",
    "router_cross_round",
    "delegated_subagent",
    "no_interaction",
]


def star(p):
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def draw_sig(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c="black")
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=10)


def main():
    parser = argparse.ArgumentParser(description="Plot aggregated RQ1 statistics JSON")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="outputs/rq1_aggregate_plot.png")
    parser.add_argument(
        "--mode",
        choices=["primary", "all"],
        default="primary",
        help="Plot only the three primary protocols plus baseline, or all available conditions.",
    )
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit(f"matplotlib unavailable: {exc}")

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))

    # --- Legacy JSON migration: normalise metric names from pre-normalisation runs ---
    for cond_data in data.get("conditions", {}).values():
        if "impact_std_final_round" in cond_data and "impact_convergence" not in cond_data:
            s = cond_data["impact_std_final_round"]
            lo, hi = s.get("ci95_low", 0), s.get("ci95_high", 0)
            cond_data["impact_convergence"] = {
                k: max(0.0, 1.0 - min(1.0, v)) if isinstance(v, (int, float)) else v
                for k, v in s.items()
            }
            # Flip CIs: lower σ-CI → upper convergence-CI
            cond_data["impact_convergence"]["ci95_low"] = max(0.0, 1.0 - min(1.0, hi))
            cond_data["impact_convergence"]["ci95_high"] = max(0.0, 1.0 - min(1.0, lo))
        if "quality_mean" in cond_data and "quality_norm" not in cond_data:
            s = cond_data["quality_mean"]
            cond_data["quality_norm"] = {
                k: max(0.0, min(1.0, (v + 0.5) / 7.5)) if isinstance(v, (int, float)) else v
                for k, v in s.items()
            }
        if "fuzzy_quality_index" in cond_data:
            s = cond_data["fuzzy_quality_index"]
            # Normalise only if values look like the old [25,85] scale
            if isinstance(s.get("mean"), (int, float)) and s.get("mean", 0) > 2.0:
                cond_data["fuzzy_quality_index"] = {
                    k: max(0.0, min(1.0, (v - 25.0) / 60.0)) if isinstance(v, (int, float)) else v
                    for k, v in s.items()
                }
        for opt in ("consensus_formation", "persuasion_success", "entropy_quality_index"):
            if opt not in cond_data:
                cond_data[opt] = {"n": 0, "mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    for pt_data in data.get("paired_tests", {}).values():
        if "impact_std_final_round" in pt_data and "impact_convergence" not in pt_data:
            s = pt_data["impact_std_final_round"]
            pt_data["impact_convergence"] = {
                k: (-v if isinstance(v, (int, float)) and k in ("mean_diff", "cohens_d_paired") else v)
                for k, v in s.items()
            }
        if "quality_mean" in pt_data and "quality_norm" not in pt_data:
            s = pt_data["quality_mean"]
            pt_data["quality_norm"] = {
                k: v / 7.5 if isinstance(v, (int, float)) and k in ("mean_diff", "cohens_d_paired") else v
                for k, v in s.items()
            }
        if "fuzzy_quality_index" in pt_data:
            s = pt_data["fuzzy_quality_index"]
            if isinstance(s.get("mean_diff"), (int, float)) and abs(s.get("mean_diff", 0)) > 2.0:
                pt_data["fuzzy_quality_index"] = {
                    k: v / 60.0 if isinstance(v, (int, float)) and k in ("mean_diff",) else v
                    for k, v in s.items()
                }
        for opt in ("consensus_formation", "persuasion_success", "entropy_quality_index"):
            if opt not in pt_data:
                pt_data[opt] = {"n_pairs": 0, "mean_diff": 0.0, "p_value_perm_two_sided": 1.0, "cohens_d_paired": 0.0}
    # ---------------------------------------------------------------------------------

    try:
        plt.style.use("seaborn-v0_8-white")
    except Exception:
        pass

    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.size": 10,
        }
    )

    preferred_conds = PRIMARY_CONDS if args.mode == "primary" else ALL_CONDS
    conds = [c for c in preferred_conds if c in data.get("conditions", {})]
    if not conds:
        raise SystemExit("No supported conditions found in aggregate JSON")
    metrics = [
        "peer_reference_rate",
        "argument_diversity",
        "consensus_formation",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8), constrained_layout=True)
    axes = axes.ravel()
    panel_prefix = {
        "peer_reference_rate": "(a)",
        "argument_diversity": "(b)",
        "consensus_formation": "(c)",
    }

    for ax, m in zip(axes, metrics):
        metric_conds = list(conds)
        # Structural-zero baseline is not informative for these design-dependent metrics
        if m in {"peer_reference_rate"}:
            metric_conds = [c for c in metric_conds if c != "no_interaction"]

        means = [data["conditions"][c][m]["mean"] for c in metric_conds]
        lows = [data["conditions"][c][m]["ci95_low"] for c in metric_conds]
        highs = [data["conditions"][c][m]["ci95_high"] for c in metric_conds]
        err_low = [means[i] - lows[i] for i in range(len(metric_conds))]
        err_high = [highs[i] - means[i] for i in range(len(metric_conds))]

        xs = list(range(len(metric_conds)))
        ax.bar(
            xs,
            means,
            color=[COLORS.get(c, "#333333") for c in metric_conds],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.92,
            width=0.72,
            zorder=3,
        )
        ax.errorbar(xs, means, yerr=[err_low, err_high], fmt="none", capsize=4, color="black")
        ax.set_xticks(xs, [LABELS[c] for c in metric_conds])
        ax.set_title(f"{panel_prefix.get(m, '')} {LABELS[m]}")
        ax.tick_params(axis="x", rotation=20)
        ax.set_axisbelow(True)
        ax.grid(False)

        # significance brackets for plotted relevant comparisons only
        plotted_pairs = []
        for i, a in enumerate(metric_conds):
            for j in range(i + 1, len(metric_conds)):
                b = metric_conds[j]
                key = f"{a}_vs_{b}" if f"{a}_vs_{b}" in data["paired_tests"] else f"{b}_vs_{a}"
                if key in data["paired_tests"]:
                    p = data["paired_tests"][key][m].get("p_value_holm_within_comparison")
                    if p is None:
                        p = data["paired_tests"][key][m].get("p_value_perm_two_sided")
                    s = star(p)
                    if s:
                        plotted_pairs.append((i, j, s))

        if plotted_pairs:
            ymax = max(highs)
            base_h = (max(means) if max(means) > 0 else 1.0) * 0.08
            if base_h <= 0:
                base_h = 0.05
            pad = max(0.02, base_h * 0.4)
            for level, (i, j, s) in enumerate(plotted_pairs):
                draw_sig(ax, i, j, ymax + pad + level * base_h * 1.45, base_h * 0.5, s)
            top = ymax + pad + len(plotted_pairs) * base_h * 1.7 + base_h * 0.6
        else:
            ymax = max(highs)
            top = ymax * 1.18 if ymax > 0 else 1.0

        if m in {
            "peer_reference_rate",
            "argument_diversity",
            "consensus_formation",
        }:
            top = min(1.0, max(top, ymax * 1.12 if ymax > 0 else 1.0))
            ax.set_ylim(0, top)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_alpha(0.5)
        ax.spines["bottom"].set_alpha(0.5)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
