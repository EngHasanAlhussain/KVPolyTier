#!/usr/bin/env python3
"""Builds a self-contained HTML report (summary table + heatmaps) from a
run_matrix_benchmark.py output directory's matrix_summary.json.

Usage: python3 report.py <outdir> [report.html]
"""
import json
import sys

SEQ_RAMP = {
    100: "#cde2fb", 150: "#b7d3f6", 200: "#9ec5f4", 250: "#86b6ef",
    300: "#6da7ec", 350: "#5598e7", 400: "#3987e5", 450: "#2a78d6",
    500: "#256abf", 550: "#1c5cab", 600: "#184f95", 650: "#104281",
    700: "#0d366b",
}
SEQ_STEPS = sorted(SEQ_RAMP.keys())


def _color_for(value: float, vmin: float, vmax: float) -> str:
    if vmax <= vmin:
        frac = 0.0
    else:
        frac = (value - vmin) / (vmax - vmin)
    frac = max(0.0, min(1.0, frac))
    idx = int(frac * (len(SEQ_STEPS) - 1))
    return SEQ_RAMP[SEQ_STEPS[idx]]


def _text_color_for(hexcolor: str) -> str:
    # crude luminance check so labels stay legible on dark cells
    r, g, b = int(hexcolor[1:3], 16), int(hexcolor[3:5], 16), int(hexcolor[5:7], 16)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#0b0b0b" if lum > 140 else "#ffffff"


def build_heatmap_html(
    title: str,
    unit: str,
    workloads: list[str],
    policies: list[str],
    values: dict[tuple[str, str], float],
    fmt: str = "{:.1f}",
) -> str:
    present = [v for v in values.values() if v is not None]
    vmin, vmax = (min(present), max(present)) if present else (0.0, 1.0)

    rows_html = []
    for w in workloads:
        cells = []
        for p in policies:
            v = values.get((w, p))
            if v is None:
                cells.append('<td class="cell cell-missing">n/a</td>')
                continue
            color = _color_for(v, vmin, vmax)
            text_color = _text_color_for(color)
            cells.append(
                f'<td class="cell" style="background:{color};color:{text_color}" '
                f'title="{w} / {p}: {fmt.format(v)} {unit}">{fmt.format(v)}</td>'
            )
        rows_html.append(f'<tr><th class="rowhead">{w}</th>{"".join(cells)}</tr>')

    header_cells = "".join(f'<th class="colhead">{p}</th>' for p in policies)
    return f"""
<div class="heatmap-block">
  <h3>{title} <span class="unit">({unit})</span></h3>
  <table class="heatmap">
    <tr><th></th>{header_cells}</tr>
    {"".join(rows_html)}
  </table>
</div>
"""


def build_summary_table_html(cells: list[dict]) -> str:
    rows = []
    for c in cells:
        lat = c["latency"]
        tier = c["tiering"]
        rows.append(
            "<tr>"
            f'<td>{c["workload"]}</td><td>{c["policy"]}</td>'
            f'<td>{lat["n_success"]}/{lat["n_requests"]}</td>'
            f'<td>{lat["ttft_s"]["p50"]*1000:.1f}</td>'
            f'<td>{lat["ttft_s"]["p99"]*1000:.1f}</td>'
            f'<td>{lat["tbt_s"]["p50"]*1000:.2f}</td>'
            f'<td>{lat["tbt_s"]["p99"]*1000:.2f}</td>'
            f'<td>{lat["e2e_s"]["p50"]:.2f}</td>'
            f'<td>{lat["request_throughput_rps"]:.2f}</td>'
            f'<td>{lat["token_throughput_tps"]:.1f}</td>'
            f'<td>{tier["dram_hit_rate"]*100:.1f}%</td>'
            f'<td>{tier["cxl_hit_rate"]*100:.1f}%</td>'
            f'<td>{tier["disk_hit_rate"]*100:.1f}%</td>'
            f'<td>{tier["promotion_count"]}</td>'
            f'<td>{tier["promotion_mb"]:.1f}</td>'
            f'<td>{tier["promotion_cumulative_latency_s"]*1000:.1f}</td>'
            f'<td>{tier.get("disk_read_count", 0)}</td>'
            f'<td>{tier.get("disk_read_mb", 0.0):.1f}</td>'
            f'<td>{tier.get("disk_read_cumulative_latency_s", 0.0)*1000:.1f}</td>'
            f'<td>{tier.get("disk_write_count", 0)}</td>'
            f'<td>{tier.get("disk_write_mb", 0.0):.1f}</td>'
            f'<td>{tier.get("disk_write_cumulative_latency_s", 0.0)*1000:.1f}</td>'
            f'<td>{tier["dram_peak_occupancy_chunks"]}</td>'
            f'<td>{tier["cxl_peak_occupancy_chunks"]}</td>'
            f'<td>{tier.get("disk_peak_occupancy_chunks", 0)}</td>'
            "</tr>"
        )
    return f"""
<table class="summary">
  <thead><tr>
    <th>Workload</th><th>Policy</th><th>OK/Total</th>
    <th>TTFT p50 (ms)</th><th>TTFT p99 (ms)</th>
    <th>TBT p50 (ms)</th><th>TBT p99 (ms)</th>
    <th>E2E p50 (s)</th>
    <th>Req/s</th><th>Tok/s</th>
    <th>DRAM hit%</th><th>CXL hit%</th><th>Disk hit%</th>
    <th>Promo count</th><th>Promo MB</th><th>Promo latency (ms)</th>
    <th>Disk reads</th><th>Disk read MB</th><th>Disk read latency (ms)</th>
    <th>Disk writes</th><th>Disk write MB</th><th>Disk write latency (ms)</th>
    <th>DRAM peak (chunks)</th><th>CXL peak (chunks)</th><th>Disk peak (chunks)</th>
  </tr></thead>
  <tbody>{"".join(rows)}</tbody>
</table>
"""


def generate_report(outdir: str, out_html: str) -> None:
    summary_path = f"{outdir}/matrix_summary.json"
    cells = json.load(open(summary_path))

    workloads = sorted({c["workload"] for c in cells})
    policies = sorted({c["policy"] for c in cells})

    def metric_map(fn):
        return {(c["workload"], c["policy"]): fn(c) for c in cells}

    tbt_p50_ms = metric_map(lambda c: c["latency"]["tbt_s"]["p50"] * 1000)
    ttft_p50_ms = metric_map(lambda c: c["latency"]["ttft_s"]["p50"] * 1000)
    tok_throughput = metric_map(lambda c: c["latency"]["token_throughput_tps"])
    dram_hit_pct = metric_map(lambda c: c["tiering"]["dram_hit_rate"] * 100)
    cxl_hit_pct = metric_map(lambda c: c["tiering"]["cxl_hit_rate"] * 100)
    disk_hit_pct = metric_map(lambda c: c["tiering"]["disk_hit_rate"] * 100)
    disk_io_mb = metric_map(lambda c: c["tiering"].get("disk_io_total_mb", 0.0))
    disk_read_lat_ms = metric_map(
        lambda c: (c["tiering"].get("disk_read_cumulative_latency_s", 0.0) * 1000)
    )
    ttft_p99_ms = metric_map(lambda c: c["latency"]["ttft_s"]["p99"] * 1000)

    heatmaps = "".join([
        build_heatmap_html("Mean TBT (p50)", "ms", workloads, policies, tbt_p50_ms, "{:.2f}"),
        build_heatmap_html("TTFT (p50)", "ms", workloads, policies, ttft_p50_ms, "{:.1f}"),
        build_heatmap_html("TTFT (p99)", "ms", workloads, policies, ttft_p99_ms, "{:.1f}"),
        build_heatmap_html("Token throughput", "tok/s", workloads, policies, tok_throughput, "{:.0f}"),
        build_heatmap_html("DRAM hit rate", "%", workloads, policies, dram_hit_pct, "{:.1f}"),
        build_heatmap_html("CXL hit rate", "%", workloads, policies, cxl_hit_pct, "{:.1f}"),
        build_heatmap_html("Disk hit rate", "%", workloads, policies, disk_hit_pct, "{:.1f}"),
        build_heatmap_html("Disk I/O volume", "MB", workloads, policies, disk_io_mb, "{:.0f}"),
        build_heatmap_html("Disk read cumulative latency", "ms", workloads, policies, disk_read_lat_ms, "{:.0f}"),
    ])

    summary_table = build_summary_table_html(cells)

    html = f"""<!doctype html>
<title>CXL Tiering Benchmark Report</title>
<style>
  :root {{
    --surface-1: #fcfcfb;
    --text-primary: #0b0b0b;
    --text-secondary: #52514e;
    --border: #e3e2dd;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --surface-1: #1a1a19;
      --text-primary: #ffffff;
      --text-secondary: #c3c2b7;
      --border: #3a3a37;
    }}
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--surface-1);
    color: var(--text-primary);
    max-width: 1200px;
    margin: 0 auto;
    padding: 24px 32px 64px;
  }}
  h1 {{ font-size: 1.5rem; margin-bottom: 4px; }}
  h2 {{ font-size: 1.15rem; margin-top: 40px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 0.95rem; margin-bottom: 6px; }}
  .subtitle {{ color: var(--text-secondary); font-size: 0.9rem; margin-bottom: 24px; }}
  .unit {{ color: var(--text-secondary); font-weight: normal; font-size: 0.8em; }}
  .heatmap-grid {{ display: flex; flex-wrap: wrap; gap: 28px; }}
  .heatmap-block {{ flex: 0 0 auto; }}
  table.heatmap {{ border-collapse: collapse; }}
  table.heatmap th, table.heatmap td {{
    padding: 8px 14px; text-align: center; font-size: 0.85rem;
    border: 2px solid var(--surface-1);
  }}
  table.heatmap th.rowhead {{ text-align: right; color: var(--text-secondary); font-weight: 600; }}
  table.heatmap th.colhead {{ color: var(--text-secondary); font-weight: 600; }}
  td.cell {{ min-width: 52px; font-variant-numeric: tabular-nums; }}
  td.cell-missing {{ color: var(--text-secondary); background: var(--surface-1); border: 1px dashed var(--border); }}
  table.summary {{
    border-collapse: collapse; width: 100%; font-size: 0.78rem;
    overflow-x: auto; display: block;
  }}
  table.summary th, table.summary td {{
    padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  table.summary th:first-child, table.summary td:first-child,
  table.summary th:nth-child(2), table.summary td:nth-child(2) {{ text-align: left; }}
  table.summary thead th {{ color: var(--text-secondary); font-weight: 600; position: sticky; top: 0; background: var(--surface-1); }}
  table.summary tbody tr:hover {{ background: color-mix(in srgb, var(--text-primary) 5%, transparent); }}
</style>

<h1>CXL Tiering Benchmark Report</h1>
<div class="subtitle">Workloads &times; cache-placement policies, Poisson-arrival streaming traces against vLLM + LMCache with DRAM&rarr;CXL tiering enabled.</div>

<h2>Heatmaps</h2>
<div class="heatmap-grid">
{heatmaps}
</div>

<h2>Full metrics table</h2>
{summary_table}
"""
    open(out_html, "w").write(html)
    print(f"Report written to {out_html}")


if __name__ == "__main__":
    outdir = sys.argv[1]
    out_html = sys.argv[2] if len(sys.argv) > 2 else f"{outdir}/report.html"
    generate_report(outdir, out_html)
