#!/usr/bin/env python3
"""Publication-style 3-panel figure for the recalibrated RQ3 rerun
(rerun_rq3_experiment.py), read from all_systems_summary.json.

Panel A: aggressor load multiplier (x) vs RAG TTFT P99 (y), one line per
         system -- the primary victim-protection claim.
Panel B: aggressor load multiplier (x) vs DRAM hit share % per workload,
         color = workload, linestyle = system.
Panel C: aggressor load multiplier (x) vs RAG TBT P50/P99 (y), one pair
         of lines per system (solid = P50, dotted = P99) -- this is
         expected to show all systems overlapping almost exactly, which
         is the point: decode-step latency is governed by GPU batching
         once tokens are already generating, not by which tier a
         request's KV cache lives in, so PolyTier's routing/shadow-
         tracking overhead (if any) would show up here, not in Panel A.

Uses matplotlib only (no seaborn dependency).

Usage:
  python3 plot_rq3_results.py results/rq3_rerun --out results/rq3_rerun/rq3_figure.png
"""
import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
})

SYSTEM_STYLE = {
    "global-LRU": {"color": "#888888", "linestyle": "--", "marker": "o", "label": "Global LRU"},
    "global-FIFO": {"color": "#c9a227", "linestyle": ":", "marker": "s", "label": "Global FIFO"},
    "global-LFU": {"color": "#b5651d", "linestyle": "-.", "marker": "^", "label": "Global LFU"},
    "partitioned": {"color": "#2a7de1", "linestyle": "-", "marker": "D", "label": "PolyTier"},
}
WORKLOAD_COLOR = {"rag": "#1b9e77", "toolagent": "#d95f02", "conversation": "#7570b3"}
WORKLOAD_LABEL = {"rag": "RAG", "toolagent": "ToolAgent", "conversation": "Conversation"}


def load_results(path: str) -> list[dict]:
    if os.path.isdir(path):
        path = os.path.join(path, "all_systems_summary.json")
    return json.load(open(path))


def _style(run: dict) -> dict:
    return SYSTEM_STYLE.get(run["system"], {"color": "black", "linestyle": "-", "marker": "x", "label": run["system"]})


def panel_a_victim_ttft_p99(ax, all_results: list[dict]) -> None:
    for run in all_results:
        style = _style(run)
        xs, ys = [], []
        for ph in run["phases"]:
            rag = ph["latency_by_workload"].get("rag")
            if not rag or rag["n_success"] == 0:
                continue
            xs.append(ph["multiplier"])
            ys.append(rag["ttft_s"]["p99"])
        ax.plot(xs, ys, color=style["color"], linestyle=style["linestyle"],
                 marker=style["marker"], label=style["label"], linewidth=2, markersize=6)
    ax.set_xlabel("Aggressor load multiplier (x baseline rate)")
    ax.set_ylabel("RAG TTFT P99 (s)")
    ax.set_title("(A) Victim tail latency vs. aggressor load")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({ph["multiplier"] for run in all_results for ph in run["phases"]}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(frameon=False, fontsize=9)


def panel_b_dram_hit_share(ax, all_results: list[dict]) -> None:
    for run in all_results:
        sys_style = _style(run)
        for workload in ("rag", "toolagent", "conversation"):
            xs, ys = [], []
            for ph in run["phases"]:
                wv = ph["tiering_by_workload"].get(workload)
                if not wv:
                    continue
                xs.append(ph["multiplier"])
                ys.append(wv["dram_hit_rate"] * 100)
            if not xs:
                continue
            ax.plot(
                xs, ys, color=WORKLOAD_COLOR[workload], linestyle=sys_style["linestyle"],
                marker=sys_style["marker"], linewidth=1.6, markersize=5, alpha=0.9,
                label=f"{WORKLOAD_LABEL[workload]} — {sys_style['label']}",
            )
    ax.set_xlabel("Aggressor load multiplier (x baseline rate)")
    ax.set_ylabel("DRAM hit share (%)")
    ax.set_title("(B) DRAM residency per workload vs. aggressor load")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({ph["multiplier"] for run in all_results for ph in run["phases"]}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5))


def panel_c_tbt_zero_overhead(ax, all_results: list[dict]) -> None:
    for run in all_results:
        style = _style(run)
        xs, p50s, p99s = [], [], []
        for ph in run["phases"]:
            rag = ph["latency_by_workload"].get("rag")
            if not rag or rag["n_success"] == 0:
                continue
            xs.append(ph["multiplier"])
            p50s.append(rag["tbt_s"]["p50"] * 1000)
            p99s.append(rag["tbt_s"]["p99"] * 1000)
        ax.plot(xs, p50s, color=style["color"], linestyle="-",
                 marker=style["marker"], linewidth=2, markersize=6,
                 label=f"{style['label']} P50")
        ax.plot(xs, p99s, color=style["color"], linestyle=":",
                 marker=style["marker"], linewidth=1.4, markersize=5, alpha=0.75,
                 label=f"{style['label']} P99")
    ax.set_xlabel("Aggressor load multiplier (x baseline rate)")
    ax.set_ylabel("RAG time-between-tokens (ms)")
    ax.set_title("(C) Decode-step latency — zero-overhead check")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({ph["multiplier"] for run in all_results for ph in run["phases"]}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(frameon=False, fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_path", help="directory containing all_systems_summary.json, or the file itself")
    ap.add_argument("--out", default=None, help="output image path (default: <results_dir>/rq3_figure.png)")
    args = ap.parse_args()

    all_results = load_results(args.results_path)
    out_path = args.out or os.path.join(
        args.results_path if os.path.isdir(args.results_path) else os.path.dirname(args.results_path),
        "rq3_figure.png",
    )

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(19, 5))
    panel_a_victim_ttft_p99(ax_a, all_results)
    panel_b_dram_hit_share(ax_b, all_results)
    panel_c_tbt_zero_overhead(ax_c, all_results)
    fig.suptitle("RQ3 (recalibrated) — PolyTier vs. Global Eviction Policies Under Aggressor Load", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
