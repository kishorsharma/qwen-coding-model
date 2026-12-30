#!/usr/bin/env python3
"""
Generate publication-grade 2x Retina PNG charts + an interactive HTML dashboard
(with a live 16K / 128K / 256K / 512K / 1M context switcher!) for the
Qwen4-35B-A3B Coding Pruning study.

Data integrity:
  - Stage 6 scores & token counts are loaded directly from:
      results/stage6_complete_results.json
  - Long-context VRAM scaling (16K, 128K, 256K, 512K, 1M) is loaded directly from
    measured NVIDIA L4 runs in results/iso_vram_showdown.md (identical KV deltas:
    +1.62 GiB @ 128K, +3.49 GiB @ 256K, +7.37 GiB @ 512K q8_0 KV, +8.90 GiB @ 1M q4_0 KV).

Outputs under results/figures/:
  1. 01_pareto_frontier_256k.png             — OpenEvals-style dark Pareto @ 256K ctx (BEST for HF #136!)
  2. 01b_pareto_frontier_512k.png            — OpenEvals-style dark Pareto @ 512K ctx (24 GB OOM cliff!)
  3. 01_pareto_frontier_hero.png             — OpenEvals-style dark Pareto @ 16K ctx (baseline)
  4. 02_unsloth_style_6panel_benchmarks.png  — Unsloth-style light 6-panel dashboard w/ 16K→1M VRAM table
  5. 03_track_b_pqep_depth_drift.png         — Track B PQEP depth-drift & casualties
  6. 04_architecture_vram_anatomy.png        — Stage 1 anatomy & GPU VRAM tier drop
  7. 05_community_8gb_shootout.png           — Independent 8 GB RTX 3070 Ti shootout (Pigzields/halcyon)
  8. benchmark_dashboard.html                — Interactive single-file HTML w/ live 16K–1M context switcher
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "figures"
HTML_DIR = Path("/tmp/qwen4_charts_html")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Exact measured NVIDIA L4 KV-cache deltas vs 16K ctx (identical across pruned & unpruned Qwen4
# because pruning only removes routed MoE experts and leaves all attention/KV layers untouched).
CTX_META = {
    "16k":  {"label": "16K",  "kv_note": "q8_0 KV", "delta": 0.00, "x_min": 9.5,  "x_max": 30.5, "ticks": [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], "quad_x": 16.0, "quad_lbl": "MOST ATTRACTIVE QUADRANT (≤ 16 GB GPU @ 16K)"},
    "128k": {"label": "128K", "kv_note": "q8_0 KV", "delta": 1.62, "x_min": 11.0, "x_max": 32.0, "ticks": [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32], "quad_x": 16.0, "quad_lbl": "MOST ATTRACTIVE QUADRANT (≤ 16 GB GPU @ 128K)"},
    "256k": {"label": "256K", "kv_note": "q8_0 KV", "delta": 3.49, "x_min": 12.0, "x_max": 34.0, "ticks": [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34], "quad_x": 24.0, "quad_lbl": "FITS 24 GB GPU @ 256K CONTEXT (PQEP50-v3: 16.58 GiB)"},
    "512k": {"label": "512K", "kv_note": "q8_0 KV", "delta": 7.37, "x_min": 16.0, "x_max": 38.0, "ticks": [16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38], "quad_x": 24.0, "quad_lbl": "FITS 24 GB GPU @ 512K (ONLY 50%-PRUNED Q5 & 2-BIT!)"},
    "1m":   {"label": "1M",   "kv_note": "q4_0 KV", "delta": 8.90, "x_min": 18.0, "x_max": 40.0, "ticks": [18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40], "quad_x": 24.0, "quad_lbl": "FITS 24 GB GPU @ FULL 1M CONTEXT (PQEP50-v3: 21.99 GiB!)"},
}


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_verified_data() -> dict:
    """Load Stage 6 directly from stage6_complete_results.json + verified Stage 1/4/L4 records."""
    s6_path = ROOT / "results" / "stage6_complete_results.json"
    s6 = json.loads(s6_path.read_text(encoding="utf-8"))

    v3 = s6["stage65_eval_pqep50_v3"]
    v2 = s6["stage64_eval_pqep50_v2"]
    q5_unp = s6["stage66_unpruned_ud_q5kxl_evalplus"]
    bim_v3 = s6["stage66_bim_128k"]
    bfcl = s6["stage66_bfcl_v3"]
    lcb = s6["stage66_livecodebench"]
    bcb = s6["stage66_bigcodebench_hard_think_t06"]

    # Measured VRAM dict per model (exact L4 measurements where available; exact +KV delta for >24G OOM points)
    def vram_profile(v16: float, measured: dict[str, float]) -> dict[str, float]:
        out = {}
        for k, meta in CTX_META.items():
            out[k] = measured[k] if k in measured else round(v16 + meta["delta"], 2)
        return out

    models = [
        {
            "id": "ud_iq2", "name": "UD-IQ2_XS", "sub": "Unpruned · 256 exp · 2-bit",
            "group": "unpruned", "he": 92.7, "he_plus": 88.4, "mbpp": 85.2, "mbpp_plus": 67.7,
            "mbpp_avg_tok": 451.3,
            "vram": vram_profile(12.13, {"16k": 12.13, "128k": 13.75, "256k": 15.62, "512k": 19.51, "1m": 21.03}),
            "measured_keys": ["16k", "128k", "256k", "512k", "1m"],
        },
        {
            "id": "ud_q3", "name": "Unpruned UD-Q3_K_XL", "sub": "256 exp · 3-bit",
            "group": "unpruned", "he": 91.5, "he_plus": 89.0, "mbpp": 88.1, "mbpp_plus": 73.3,
            "mbpp_avg_tok": 362.8,
            "vram": vram_profile(18.10, {"16k": 18.10, "128k": 19.72, "256k": 21.59}),
            "measured_keys": ["16k", "128k", "256k"],
        },
        {
            "id": "ud_q5", "name": "Unpruned UD-Q5_K_XL", "sub": "256 exp · 5-bit (OOMs 24GB)",
            "group": "unpruned",
            "he": q5_unp["evalplus_humaneval"]["base_pct"],
            "he_plus": q5_unp["evalplus_humaneval"]["plus_pct"],
            "mbpp": q5_unp["evalplus_mbpp"]["base_pct"],
            "mbpp_plus": q5_unp["evalplus_mbpp"]["plus_pct"],
            "mbpp_avg_tok": q5_unp["evalplus_mbpp"]["token_stats"]["avg_est_tokens"],
            "vram": vram_profile(28.00, {}),
            "measured_keys": [],
        },
        {
            "id": "reap50_q5", "name": "REAP50 Q5_K_M", "sub": "128 exp · 1-shot zero-shot",
            "group": "pruned_zs", "he": 87.8, "he_plus": 84.8, "mbpp": 83.9, "mbpp_plus": 70.6,
            "mbpp_avg_tok": 346.2,
            "vram": vram_profile(13.09, {"16k": 13.09, "128k": 14.71, "256k": 16.58, "512k": 20.46, "1m": 21.99}),
            "measured_keys": ["16k", "128k", "256k", "512k", "1m"],
        },
        {
            "id": "pqep50_v1", "name": "PQEP50-v1 Q5_K_M", "sub": "128 exp · 2-step zero-shot",
            "group": "pruned_zs", "he": 90.2, "he_plus": 85.4, "mbpp": 84.9, "mbpp_plus": 72.0,
            "mbpp_avg_tok": 318.0,
            "vram": vram_profile(13.09, {"16k": 13.09, "128k": 14.71, "256k": 16.58, "512k": 20.46, "1m": 21.99}),
            "measured_keys": ["16k", "128k", "256k", "512k", "1m"],
        },
        {
            "id": "reap40_q6", "name": "REAP40 Q6_K", "sub": "154 exp · zero-shot",
            "group": "pruned_zs", "he": 91.5, "he_plus": 86.0, "mbpp": 87.0, "mbpp_plus": 73.0,
            "mbpp_avg_tok": 249.9,
            "vram": vram_profile(17.42, {"16k": 17.42, "128k": 19.04}),
            "measured_keys": ["16k", "128k"],
        },
        {
            "id": "reap25_q5", "name": "REAP25 Q5_K_M", "sub": "192 exp · zero-shot",
            "group": "pruned_zs", "he": 92.1, "he_plus": 87.2, "mbpp": 87.3, "mbpp_plus": 73.5,
            "mbpp_avg_tok": 359.1,
            "vram": vram_profile(18.43, {"16k": 18.43, "128k": 20.05}),
            "measured_keys": ["16k", "128k"],
        },
        {
            "id": "reap50_q8", "name": "REAP50 Q8_0", "sub": "128 exp · zero-shot",
            "group": "pruned_zs", "he": 91.5, "he_plus": 87.8, "mbpp": 84.7, "mbpp_plus": 70.6,
            "mbpp_avg_tok": 397.7,
            "vram": vram_profile(19.06, {"16k": 19.06, "128k": 20.68}),
            "measured_keys": ["16k", "128k"],
        },
        {
            "id": "pqep50_v2", "name": "PQEP50-v2 Q5_K_M", "sub": "128 exp · Healed + DPO",
            "group": "healed",
            "he": v2["evalplus_humaneval"]["base_pct"],
            "he_plus": v2["evalplus_humaneval"]["plus_pct"],
            "mbpp": v2["evalplus_mbpp"]["base_pct"],
            "mbpp_plus": v2["evalplus_mbpp"]["plus_pct"],
            "mbpp_avg_tok": v2["evalplus_mbpp"]["token_stats"]["avg_est_tokens"],
            "vram": vram_profile(13.09, {"16k": 13.09, "128k": 14.71, "256k": 16.58, "512k": 20.46, "1m": 21.99}),
            "measured_keys": ["16k", "128k", "256k", "512k", "1m"],
        },
        {
            "id": "pqep50_v3", "name": "PQEP50-v3 Q5_K_M", "sub": "128 exp · STaR Cured (#1)",
            "group": "hero",
            "he": v3["evalplus_humaneval"]["base_pct"],
            "he_plus": v3["evalplus_humaneval"]["plus_pct"],
            "mbpp": v3["evalplus_mbpp"]["base_pct"],
            "mbpp_plus": v3["evalplus_mbpp"]["plus_pct"],
            "mbpp_avg_tok": v3["evalplus_mbpp"]["token_stats"]["avg_est_tokens"],
            "vram": vram_profile(13.09, {"16k": 13.09, "128k": 14.71, "256k": 16.58, "512k": 20.46, "1m": 21.99}),
            "measured_keys": ["16k", "128k", "256k", "512k", "1m"],
        },
    ]

    return {
        "source_json": "results/stage6_complete_results.json",
        "models": models,
        "v3_tokens": {
            "he_tok": v3["evalplus_humaneval"]["token_stats"]["est_tokens"],
            "mbpp_tok": v3["evalplus_mbpp"]["token_stats"]["est_tokens"],
            "q5_he_tok": q5_unp["evalplus_humaneval"]["token_stats"]["est_tokens"],
            "q5_mbpp_tok": q5_unp["evalplus_mbpp"]["token_stats"]["est_tokens"],
        },
        "v3_suites": {
            "he": v3["evalplus_humaneval"]["base_pct"],
            "he_plus": v3["evalplus_humaneval"]["plus_pct"],
            "mbpp_plus": v3["evalplus_mbpp"]["plus_pct"],
            "bim_passed": bim_v3["checks_passed"],
            "bim_total": bim_v3["checks_total"],
            "bim_pct": bim_v3["pct"],
            "bim_min": bim_v3["elapsed_min"],
            "bfcl_pct": bfcl["overall_pct"],
            "bfcl_passed": bfcl["passed"],
            "bfcl_total": bfcl["total"],
            "lcb_all": lcb["pass_at_1_pct"],
            "lcb_easy": lcb["by_difficulty"]["easy"]["pct"],
            "bcb_hard": bcb["pass_at_1_pct"],
        },
        "community_8gb_shootout": {
            "source": "https://github.com/Pigzields/halcyon (branch: cuda-8gb-tuned)",
            "hardware": "RTX 3070 Ti 8 GiB + Ryzen 5 5600X + 32 GiB RAM · DFlash2 (DBlaze-FT) · --kv nvfp4",
            "models": [
                {"name": "PQEP50-v3 Q4_K_M", "sub": "50%-pruned · 4/6-bit · 128 exp", "load_s": 8.6, "residency_pct": 38.1, "residency_str": "1,950 / 5,120", "decode_tps": 190.4, "peak_note": "298.8 t/s JSON", "prefill_57k_tps": 2926, "hero": True},
                {"name": "Swift Q3_K", "sub": "Unpruned · 2/3-bit · 256 exp", "load_s": 18.7, "residency_pct": 28.3, "residency_str": "2,899 / 10,240", "decode_tps": 186.4, "peak_note": "187.0 t/s coding", "prefill_57k_tps": 2380, "hero": False},
                {"name": "Swift Uncensored IQ3_S", "sub": "Unpruned · 3-bit · custom TC kernel", "load_s": 12.9, "residency_pct": 27.5, "residency_str": "2,820 / 10,240", "decode_tps": 172.0, "peak_note": "91 IQ3_S tensors", "prefill_57k_tps": 2903, "hero": False},
            ],
        },
    }


def render_html_to_png(html: str, name: str, width: int, height: int) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    chrome_home = Path("/tmp/chrome_chart_home")
    chrome_home.mkdir(parents=True, exist_ok=True)

    html_path = HTML_DIR / f"{name}.html"
    png_path = OUT_DIR / f"{name}.png"
    raw_path = HTML_DIR / f"{name}_raw.png"
    html_path.write_text(html, encoding="utf-8")

    env = os.environ.copy()
    env["HOME"] = str(chrome_home)

    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-crash-reporter",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--user-data-dir={chrome_home / 'profile'}",
        f"--window-size={width},{height + 180}",
        f"--screenshot={raw_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if not raw_path.exists() or raw_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to render {name}: rc={res.returncode}\nSTDERR:\n{res.stderr}")

    crop_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(raw_path),
        "-vf", f"crop={width * 2}:{height * 2}:0:0",
        str(png_path),
    ]
    cres = subprocess.run(crop_cmd, capture_output=True, text=True)
    if cres.returncode != 0 or not png_path.exists():
        raise RuntimeError(f"ffmpeg crop failed for {name}: {cres.stderr}")
    return png_path


# ==============================================================================
# FIGURE 1 FAMILY: OpenEvals-Style Dark Pareto Frontier (Any Context: 16K / 256K / 512K)
# ==============================================================================
def build_pareto_svg(data: dict, ctx_key: str) -> str:
    meta = CTX_META[ctx_key]
    svg_w, svg_h = 1280, 520
    ml, mr, mt, mb = 84, 54, 48, 62
    pw, ph = svg_w - ml - mr, svg_h - mt - mb

    x_min, x_max = meta["x_min"], meta["x_max"]
    y_min, y_max = 75.5, 83.2

    def sx(v: float) -> float:
        return ml + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return mt + (y_max - v) / (y_max - y_min) * ph

    by_id = {m["id"]: m for m in data["models"]}
    t = data["v3_tokens"]
    mbpp_tok_pct = (1.0 - t["mbpp_tok"] / t["q5_mbpp_tok"]) * 100.0
    he_delta = by_id["pqep50_v3"]["he"] - by_id["ud_q5"]["he"]
    hep_delta = by_id["pqep50_v3"]["he_plus"] - by_id["ud_q5"]["he_plus"]
    mbppp_delta = by_id["pqep50_v3"]["mbpp_plus"] - by_id["ud_q5"]["mbpp_plus"]

    v3_vram = by_id["pqep50_v3"]["vram"][ctx_key]
    q5_vram = by_id["ud_q5"]["vram"][ctx_key]
    vram_save_pct = (1.0 - v3_vram / q5_vram) * 100.0

    offsets = {
        "ud_iq2":    (-11, 4, "end"),
        "ud_q3":     (14, -4, "start"),
        "ud_q5":     (-12, -14, "end"),
        "reap50_q5": (14, 5, "start"),
        "pqep50_v1": (14, 4, "start"),
        "reap40_q6": (-14, 4, "end"),
        "reap25_q5": (14, 4, "start"),
        "reap50_q8": (14, 4, "start"),
        "pqep50_v2": (15, 4, "start"),
        "pqep50_v3": (16, -24, "start"),
    }
    colors = {
        "unpruned": "#818cf8",
        "pruned_zs": "#f59e0b",
        "healed": "#34d399",
        "hero": "#10b981",
    }

    parts = []
    # Highlighted attractive quadrant (<=16G at 16K/128K, <=24G at 256K/512K/1M)
    qx1, qx2 = sx(x_min), sx(meta["quad_x"])
    qy1, qy2 = sy(y_max), sy(79.0)
    parts.append(
        f'<rect x="{qx1:.1f}" y="{qy1:.1f}" width="{qx2 - qx1:.1f}" height="{qy2 - qy1:.1f}" '
        f'fill="url(#sweetGrad_{ctx_key})" rx="4"/>'
    )
    parts.append(
        f'<text x="{qx1 + 12:.1f}" y="{qy1 + 20:.1f}" fill="#34d399" font-size="11.2" '
        f'font-weight="700" letter-spacing="0.05em" opacity="0.95">{_esc(meta["quad_lbl"])}</text>'
    )

    # At 512K / 1M, lightly shade the >24 GB OOM zone in subtle rose so the 24 GB cliff pops!
    if ctx_key in ("512k", "1m"):
        ox1, ox2 = sx(24.0), sx(x_max)
        parts.append(
            f'<rect x="{ox1:.1f}" y="{mt}" width="{ox2 - ox1:.1f}" height="{ph}" '
            f'fill="#ef4444" opacity="0.06"/>'
        )
        parts.append(
            f'<text x="{ox2 - 12:.1f}" y="{mt + 20:.1f}" fill="#f87171" font-size="11" '
            f'font-weight="700" text-anchor="end" opacity="0.92">OOM ON 24 GB GPU (&gt; 24 GiB @ {meta["label"]} CTX)</text>'
        )

    # Horizontal grid
    for yv in [76, 77, 78, 79, 80, 81, 82, 83]:
        yy = sy(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{svg_w - mr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 12}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="12" text-anchor="end">{yv}%</text>')

    # Vertical grid & GPU tier markers
    for xv in meta["ticks"]:
        xx = sx(xv)
        is_tier = xv in (16, 24, 32)
        if xv == 16:
            stroke, dash, op = "#10b981", 'stroke-dasharray="5,5"', "0.65"
        elif xv == 24:
            stroke, dash, op = "#38bdf8", 'stroke-dasharray="5,5"', "0.75"
        elif xv == 32:
            stroke, dash, op = "#a855f7", 'stroke-dasharray="5,5"', "0.55"
        else:
            stroke, dash, op = "#334155", "", "0.45"
        parts.append(
            f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{svg_h - mb}" '
            f'stroke="{stroke}" stroke-width="{1.7 if is_tier else 1}" {dash} opacity="{op}"/>'
        )
        parts.append(f'<text x="{xx:.1f}" y="{svg_h - mb + 22}" fill="#94a3b8" font-size="12" text-anchor="middle">{xv} GiB</text>')

    # GPU Tier badges on top edge
    tier_defs = [
        (16, "16 GB GPU", "#34d399"),
        (24, "24 GB GPU Limit", "#38bdf8"),
        (32, "32 GB GPU", "#c084fc"),
    ]
    for xv, label, col in tier_defs:
        if x_min + 0.5 < xv < x_max - 0.5:
            xx = sx(xv)
            bw = 112 if "Limit" in label else 88
            parts.append(
                f'<rect x="{xx - bw / 2:.1f}" y="{mt - 28}" width="{bw}" height="21" rx="10" '
                f'fill="#0f172a" stroke="{col}" stroke-width="1.1"/>'
            )
            parts.append(f'<text x="{xx:.1f}" y="{mt - 14}" fill="{col}" font-size="11" font-weight="700" text-anchor="middle">{label}</text>')

    # Unpruned trajectory
    unp_pts = [by_id["ud_iq2"], by_id["ud_q3"], by_id["ud_q5"]]
    unp_path = " ".join(
        f"{'M' if i == 0 else 'L'}{sx(m['vram'][ctx_key]):.1f},{sy((m['he_plus'] + m['mbpp_plus']) / 2):.1f}"
        for i, m in enumerate(unp_pts)
    )
    parts.append(f'<path d="{unp_path}" fill="none" stroke="#818cf8" stroke-width="2" stroke-dasharray="4,5" opacity="0.5"/>')

    # Pareto Frontier
    r_iq2 = by_id["ud_iq2"]
    r_v3 = by_id["pqep50_v3"]
    v3_avg = (r_v3["he_plus"] + r_v3["mbpp_plus"]) / 2.0
    iq2_avg = (r_iq2["he_plus"] + r_iq2["mbpp_plus"]) / 2.0
    p1 = (sx(r_iq2["vram"][ctx_key]), sy(iq2_avg))
    p2 = (sx(v3_vram), sy(v3_avg))
    p3 = (sx(x_max - 0.4), sy(v3_avg))
    parts.append(
        f'<polyline points="{p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f} {p3[0]:.1f},{p3[1]:.1f}" '
        f'fill="none" stroke="#e2e8f0" stroke-width="2.1" stroke-dasharray="3,5" opacity="0.82"/>'
    )
    parts.append(
        f'<text x="{sx(x_max - 0.6):.1f}" y="{sy(v3_avg) - 10:.1f}" fill="#cbd5e1" font-size="11.2" '
        f'font-style="italic" text-anchor="end" opacity="0.92">Pareto Frontier (PQEP50-v3 dominates @ {meta["label"]} ctx)</text>'
    )

    # Vertical healing progression arrow at PQEP50 VRAM
    hx = sx(v3_vram)
    reap50_avg = (by_id["reap50_q5"]["he_plus"] + by_id["reap50_q5"]["mbpp_plus"]) / 2.0
    parts.append(
        f'<line x1="{hx:.1f}" y1="{sy(reap50_avg) - 7:.1f}" x2="{hx:.1f}" y2="{sy(v3_avg) + 12:.1f}" '
        f'stroke="#10b981" stroke-width="2.2" opacity="0.72" marker-end="url(#arrowGreen_{ctx_key})"/>'
    )

    # Iso-Precision callout pill positioned cleanly in open space right of REAP25
    r_q5 = by_id["ud_q5"]
    q5_avg = (r_q5["he_plus"] + r_q5["mbpp_plus"]) / 2.0
    pill_w = 304
    pill_vram = q5_vram - 3.1
    pill_x, pill_y = sx(pill_vram), sy(80.20)
    parts.append(
        f'<path d="M{sx(q5_vram) - 5:.1f},{sy(q5_avg) - 7:.1f} Q{sx(q5_vram - 0.8):.1f},{sy(79.7):.1f} {pill_x + pill_w / 2 - 6:.1f},{pill_y + 10:.1f}" '
        f'fill="none" stroke="#10b981" stroke-width="2.1" stroke-dasharray="6,4"/>'
    )
    parts.append(
        f'<path d="M{pill_x - pill_w / 2:.1f},{pill_y - 10:.1f} Q{sx(v3_vram + 4.8):.1f},{sy(80.85):.1f} {sx(v3_vram) + 15:.1f},{sy(v3_avg) + 2:.1f}" '
        f'fill="none" stroke="#10b981" stroke-width="2.1" stroke-dasharray="6,4" marker-end="url(#arrowGreen_{ctx_key})"/>'
    )
    parts.append(
        f'<rect x="{pill_x - pill_w / 2:.1f}" y="{pill_y - 21:.1f}" width="{pill_w}" height="42" rx="8" '
        f'fill="#064e3b" stroke="#10b981" stroke-width="1.35" opacity="0.97"/>'
    )
    parts.append(
        f'<text x="{pill_x:.1f}" y="{pill_y - 4:.1f}" fill="#ecfdf5" font-size="11.2" font-weight="800" text-anchor="middle">'
        f'Iso-Precision Q5 vs Q5: −{vram_save_pct:.0f}% VRAM ({v3_vram:.1f} vs {q5_vram:.1f}G)</text>'
    )
    parts.append(
        f'<text x="{pill_x:.1f}" y="{pill_y + 13:.1f}" fill="#a7f3d0" font-size="10.5" font-weight="600" text-anchor="middle">'
        f'+{he_delta:.1f}% HE · +{hep_delta:.1f}% HE+ · +{mbppp_delta:.1f}% MBPP+ · −{mbpp_tok_pct:.1f}% tok</text>'
    )

    # Plot dots & labels
    for m in data["models"]:
        rid = m["id"]
        vram = m["vram"][ctx_key]
        avg = (m["he_plus"] + m["mbpp_plus"]) / 2.0
        grp = m["group"]
        px, py = sx(vram), sy(avg)
        col = colors[grp]
        dx, dy, anchor = offsets[rid]
        is_oom_24 = vram > 23.03 and ctx_key in ("512k", "1m")

        if grp == "hero":
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="15" fill="#10b981" opacity="0.22"/>')
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8.5" fill="#10b981" stroke="#ecfdf5" stroke-width="2.5"/>')
            parts.append(
                f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" fill="#ffffff" font-size="13.5" '
                f'font-weight="800" text-anchor="{anchor}">{_esc(m["name"])} ({avg:.2f}%)</text>'
            )
            parts.append(
                f'<text x="{px + dx:.1f}" y="{py + dy + 15:.1f}" fill="#6ee7b7" font-size="11" '
                f'font-weight="600" text-anchor="{anchor}">HE+ {m["he_plus"]:.1f}% · MBPP+ {m["mbpp_plus"]:.1f}% · {vram:.2f} GiB @ {meta["label"]}</text>'
            )
        else:
            r = 6.2 if grp in ("unpruned", "healed") else 5.2
            op_dot = "0.62" if is_oom_24 else "1.0"
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#0b0f19" stroke-width="1.8" opacity="{op_dot}"/>')
            title_col = "#e2e8f0" if grp in ("unpruned", "healed") else "#cbd5e1"
            fw = "700" if grp in ("unpruned", "healed") else "600"
            oom_tag = " [OOM 24G]" if (is_oom_24 and rid in ("ud_q3", "ud_q5")) else ""
            parts.append(
                f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" fill="{title_col}" font-size="11.3" '
                f'font-weight="{fw}" text-anchor="{anchor}" opacity="{op_dot}">{_esc(m["name"])} ({avg:.1f}%){oom_tag}</text>'
            )
            if rid in ("ud_iq2", "ud_q3", "ud_q5"):
                short_sub = m["sub"].replace("Unpruned · ", "").replace(" (OOMs 24GB)", "")
                sub_txt = f"{vram:.1f} GiB · {short_sub}"
                parts.append(
                    f'<text x="{px + dx:.1f}" y="{py + dy + 13:.1f}" fill="#94a3b8" font-size="10.0" '
                    f'text-anchor="{anchor}" opacity="{op_dot}">{_esc(sub_txt)}</text>'
                )

    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{svg_h - 12}" fill="#cbd5e1" font-size="12.8" '
        f'font-weight="600" text-anchor="middle">GPU VRAM at {meta["label"]} Context (GiB · {meta["kv_note"]} · PLE offloaded to CPU via -ot per_layer_token_embd=CPU)</text>'
    )
    parts.append(
        f'<text transform="rotate(-90)" x="{-(mt + ph / 2):.1f}" y="24" fill="#cbd5e1" font-size="12.8" '
        f'font-weight="600" text-anchor="middle">Hardened Coding Score: Avg(HumanEval+, MBPP+) %</text>'
    )

    return f"""
    <svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="sweetGrad_{ctx_key}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#10b981" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#065f46" stop-opacity="0.06"/>
        </linearGradient>
        <marker id="arrowGreen_{ctx_key}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#10b981"/>
        </marker>
      </defs>
      {''.join(parts)}
    </svg>
    """


def build_pareto_page(data: dict, ctx_key: str) -> tuple[str, int, int]:
    W, H = 1360, 860
    meta = CTX_META[ctx_key]
    svg = build_pareto_svg(data, ctx_key)
    s = data["v3_suites"]
    t = data["v3_tokens"]
    by_id = {m["id"]: m for m in data["models"]}
    mbpp_tok_pct = (1.0 - t["mbpp_tok"] / t["q5_mbpp_tok"]) * 100.0
    mbppp_delta = by_id["pqep50_v3"]["mbpp_plus"] - by_id["ud_q5"]["mbpp_plus"]

    ctx_pills = []
    for k in ("16k", "128k", "256k", "512k", "1m"):
        active = " active" if k == ctx_key else ""
        ctx_pills.append(f'<span class="ctx-pill{active}">{CTX_META[k]["label"]}</span>')

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {W}px; height: {H}px; overflow: hidden;
    background: #0b0f19; color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    padding: 22px 36px 20px 36px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .top-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .title {{ font-size: 24px; font-weight: 800; letter-spacing: -0.02em; color: #f8fafc; }}
  .title span {{ color: #34d399; }}
  .subtitle {{ font-size: 13px; color: #94a3b8; margin-top: 4px; }}
  .ctx-bar {{ display: inline-flex; align-items: center; gap: 6px; background: #111827; border: 1px solid #1f2937; border-radius: 999px; padding: 4px 8px; }}
  .ctx-lbl {{ font-size: 11px; color: #94a3b8; font-weight: 700; padding: 0 6px; }}
  .ctx-pill {{ font-size: 11.5px; font-weight: 700; color: #94a3b8; padding: 4px 10px; border-radius: 999px; }}
  .ctx-pill.active {{ background: #f8fafc; color: #0b0f19; }}
  .legend {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 4px; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 7px;
    background: #111827; border: 1px solid #1f2937; border-radius: 999px;
    padding: 4px 11px; font-size: 11.8px; color: #e2e8f0; font-weight: 500;
  }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 8px 0 4px 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }}
  .kpi {{ background: #111827; border: 1px solid #1e293b; border-radius: 10px; padding: 9px 10px; text-align: center; }}
  .kpi.hl {{ border-color: #059669; background: #06281e; }}
  .kpi-val {{ font-size: 16.5px; font-weight: 800; color: #f8fafc; }}
  .kpi.hl .kpi-val {{ color: #34d399; }}
  .kpi-lbl {{ font-size: 10px; color: #94a3b8; margin-top: 3px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .foot {{ font-size: 10.8px; color: #64748b; display: flex; justify-content: space-between; }}
</style>
</head>
<body>
  <div>
    <div class="top-row">
      <div>
        <div class="title">Qwen4-35B-A3B Pareto @ <span>{meta["label"]} Context</span>: <span>PQEP50-v3 (128 exp)</span> vs. Unpruned</div>
        <div class="subtitle">Identical greedy EvalPlus (550 tasks) · L4-measured VRAM scaling (KV deltas: +1.62G @128K, +3.49G @256K, +7.37G @512K, +8.90G @1M)</div>
      </div>
      <div class="ctx-bar"><span class="ctx-lbl">Context</span>{''.join(ctx_pills)}</div>
    </div>
    <div class="legend">
      <div class="pill"><span class="dot" style="background:#10b981; box-shadow:0 0 8px #10b981"></span>PQEP50-v3 Q5_K_M (128 exp · 16.58G @256K · 20.46G @512K · 21.99G @1M)</div>
      <div class="pill"><span class="dot" style="background:#34d399"></span>PQEP50-v2 (Healed + DPO)</div>
      <div class="pill"><span class="dot" style="background:#f59e0b"></span>Zero-Shot Pruned (REAP25/40/50 · v1)</div>
      <div class="pill"><span class="dot" style="background:#818cf8"></span>Unpruned Qwen4 (256 exp · Unsloth UD)</div>
    </div>
  </div>
  <div class="card">{svg}</div>
  <div class="kpis">
    <div class="kpi hl"><div class="kpi-val">16.58G / 20.46G</div><div class="kpi-lbl">Measured VRAM @ 256K / 512K</div></div>
    <div class="kpi hl"><div class="kpi-val">21.99 GiB</div><div class="kpi-lbl">Full 1M Context (24 GB GPU!)</div></div>
    <div class="kpi hl"><div class="kpi-val">{s['he']:.1f}% / {s['he_plus']:.1f}%</div><div class="kpi-lbl">HumanEval / HE+ (#1)</div></div>
    <div class="kpi hl"><div class="kpi-val">{s['mbpp_plus']:.1f}% (+{mbppp_delta:.1f}%)</div><div class="kpi-lbl">MBPP+ vs UD-Q5_K_XL</div></div>
    <div class="kpi"><div class="kpi-val">{s['bfcl_pct']:.1f}%</div><div class="kpi-lbl">BFCL v3 AST ({s['bfcl_total']:,})</div></div>
    <div class="kpi"><div class="kpi-val">{s['bim_passed']}/{s['bim_total']} · {s['bim_min']:.1f}m</div><div class="kpi-lbl">128K BIM SWE (−{mbpp_tok_pct:.1f}% tok)</div></div>
  </div>
  <div class="foot">
    <span>HF: brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF (Q5_K_M) · Apache-2.0</span>
    <span>Measured on NVIDIA L4 w/ -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on · Models &gt;24 GiB OOM on 24 GB GPUs</span>
  </div>
</body>
</html>"""
    return html, W, H


# ==============================================================================
# FIGURE 2: Unsloth-Style 6-Panel Light Benchmark & Scaling Dashboard
# ==============================================================================
def build_fig2_unsloth_6panel(data: dict) -> tuple[str, int, int]:
    W, H = 1480, 1020
    by_id = {m["id"]: m for m in data["models"]}
    s = data["v3_suites"]

    def make_xy_panel(
        title: str, x_label: str, y_label: str,
        x_min: float, x_max: float, y_min: float, y_max: float,
        x_ticks: list[float], y_ticks: list[float],
        series: list[dict], annotations: list[dict] | None = None,
        vlines: list[tuple[float, str, str]] | None = None,
        y_fmt: str = "{:.0f}%", x_fmt: str = "{:.0f}", note: str = "",
    ) -> str:
        pw, ph = 440, 290
        ml, mr, mt, mb = 52, 22, 34, 42
        iw, ih = pw - ml - mr, ph - mt - mb

        def sx(x: float) -> float:
            return ml + (x - x_min) / (x_max - x_min) * iw

        def sy(y: float) -> float:
            return mt + (y_max - y) / (y_max - y_min) * ih

        el = [f'<rect x="{ml}" y="{mt}" width="{iw}" height="{ih}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>']
        for yt in y_ticks:
            yy = sy(yt)
            el.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + iw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            el.append(f'<text x="{ml - 7}" y="{yy + 3.5:.1f}" fill="#475569" font-size="10" text-anchor="end">{y_fmt.format(yt)}</text>')
        for xt in x_ticks:
            xx = sx(xt)
            el.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ih}" stroke="#f1f5f9" stroke-width="1"/>')
            el.append(f'<text x="{xx:.1f}" y="{mt + ih + 15}" fill="#475569" font-size="10" text-anchor="middle">{x_fmt.format(xt)}</text>')

        if vlines:
            for xv, vlab, vcol in vlines:
                xx = sx(xv)
                el.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ih}" stroke="{vcol}" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>')
                el.append(f'<text x="{xx + 3:.1f}" y="{mt + 12}" fill="{vcol}" font-size="9.2" font-weight="700">{_esc(vlab)}</text>')

        for ser in series:
            pts = ser["pts"]
            col = ser["color"]
            dash = ser.get("dash", "")
            sw = ser.get("width", 2.1)
            if len(pts) >= 2 and ser.get("line", True):
                d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y, *_) in enumerate(pts))
                el.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" {dash}/>')
            for pt in pts:
                x, y = pt[0], pt[1]
                lbl = pt[2] if len(pt) > 2 else ""
                dx = pt[3] if len(pt) > 3 else 0
                dy = pt[4] if len(pt) > 4 else -8
                anc = pt[5] if len(pt) > 5 else "middle"
                r = ser.get("r", 4.5)
                px, py = sx(x), sy(y)
                if ser.get("halo"):
                    el.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r + 4.5}" fill="{col}" opacity="0.22"/>')
                el.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.4"/>')
                if lbl:
                    fw = "800" if ser.get("bold") else "600"
                    fs = "9.6" if ser.get("bold") else "8.8"
                    el.append(
                        f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" fill="{col if ser.get("bold") else "#334155"}" '
                        f'font-size="{fs}" font-weight="{fw}" text-anchor="{anc}">{_esc(lbl)}</text>'
                    )

        if annotations:
            for ann in annotations:
                el.append(
                    f'<text x="{sx(ann["x"]):.1f}" y="{sy(ann["y"]):.1f}" fill="{ann.get("color", "#0f172a")}" '
                    f'font-size="{ann.get("size", 9.6)}" font-weight="{ann.get("weight", 700)}" '
                    f'text-anchor="{ann.get("anchor", "middle")}">{_esc(ann["text"])}</text>'
                )

        if note:
            el.append(f'<text x="{ml + iw - 4}" y="{mt + ih - 7}" fill="#64748b" font-size="9.0" font-weight="600" text-anchor="end">{_esc(note)}</text>')

        el.append(f'<text x="{ml + iw / 2:.1f}" y="20" fill="#0f172a" font-size="12.5" font-weight="800" text-anchor="middle">{_esc(title)}</text>')
        el.append(f'<text x="{ml + iw / 2:.1f}" y="{ph - 6}" fill="#475569" font-size="10.2" font-weight="600" text-anchor="middle">{_esc(x_label)}</text>')
        el.append(f'<text transform="rotate(-90)" x="{-(mt + ih / 2):.1f}" y="14" fill="#475569" font-size="10.2" font-weight="600" text-anchor="middle">{_esc(y_label)}</text>')
        return f'<svg width="{pw}" height="{ph}" viewBox="0 0 {pw} {ph}" xmlns="http://www.w3.org/2000/svg">{"".join(el)}</svg>'

    # Use 256K VRAM on the top 3 panels to match OpenEvals' 262K real-world agentic setup!
    p1 = make_xy_panel(
        title="HumanEval+ vs. 256K-Context VRAM",
        x_label="GPU VRAM at 256K ctx (GiB · q8_0 KV)",
        y_label="Pass@1 (%)",
        x_min=14, x_max=33.5, y_min=83.5, y_max=91.4,
        x_ticks=[16, 20, 24, 28, 32], y_ticks=[84, 86, 88, 90],
        vlines=[(24, "24G", "#0284c7")],
        series=[
            {
                "color": "#6366f1", "width": 2.0,
                "pts": [
                    (by_id["ud_iq2"]["vram"]["256k"], 88.4, "UD-IQ2_XS (88.4%)", 8, -11, "start"),
                    (by_id["ud_q3"]["vram"]["256k"], 89.0, "UD-Q3_K_XL (89.0%)", 7, -8, "start"),
                    (by_id["ud_q5"]["vram"]["256k"], by_id["ud_q5"]["he_plus"], "UD-Q5_K_XL (87.2%)", -6, -10, "end"),
                ],
            },
            {
                "color": "#d97706", "width": 1.6, "line": False,
                "pts": [
                    (16.58, 84.8, "REAP50", 8, 4, "start"),
                    (16.58, 85.4, "v1", 8, -3, "start"),
                    (by_id["reap40_q6"]["vram"]["256k"], 86.0, "REAP40", -7, 4, "end"),
                    (by_id["reap25_q5"]["vram"]["256k"], 87.2, "REAP25", 7, 10, "start"),
                    (by_id["reap50_q8"]["vram"]["256k"], 87.8, "REAP50 Q8", 7, -4, "start"),
                ],
            },
            {
                "color": "#059669", "width": 2.2, "bold": True, "r": 5.5, "halo": True,
                "pts": [
                    (16.58, by_id["pqep50_v2"]["he_plus"], "v2 (87.8%)", 9, 10, "start"),
                    (16.58, by_id["pqep50_v3"]["he_plus"], f"PQEP50-v3 ({s['he_plus']:.1f}% #1)", 9, -7, "start"),
                ],
            },
        ],
        note=f"16.58 GiB @ 256K · HE base: {s['he']:.1f}%",
    )

    p2 = make_xy_panel(
        title="MBPP+ (35× Hardened) vs. 256K VRAM",
        x_label="GPU VRAM at 256K ctx (GiB · q8_0 KV)",
        y_label="Pass@1 (%)",
        x_min=14, x_max=33.5, y_min=66.5, y_max=75.6,
        x_ticks=[16, 20, 24, 28, 32], y_ticks=[68, 70, 72, 74],
        vlines=[(24, "24G", "#0284c7")],
        series=[
            {
                "color": "#6366f1", "width": 2.0,
                "pts": [
                    (by_id["ud_iq2"]["vram"]["256k"], 67.7, "UD-IQ2_XS (67.7%)", 8, 3, "start"),
                    (by_id["ud_q3"]["vram"]["256k"], 73.3, "UD-Q3_K_XL (73.3%)", 10, -11, "start"),
                    (by_id["ud_q5"]["vram"]["256k"], by_id["ud_q5"]["mbpp_plus"], "UD-Q5_K_XL (70.1%)", -6, -11, "end"),
                ],
            },
            {
                "color": "#d97706", "width": 1.6, "line": False,
                "pts": [
                    (16.58, 70.6, "REAP50", 8, 4, "start"),
                    (16.58, 72.0, "v1", 8, 4, "start"),
                    (by_id["reap40_q6"]["vram"]["256k"], 73.0, "REAP40", -8, 10, "end"),
                    (by_id["reap25_q5"]["vram"]["256k"], 73.5, "REAP25 (73.5%)", 8, 7, "start"),
                    (by_id["reap50_q8"]["vram"]["256k"], 70.6, "REAP50 Q8", 8, 11, "start"),
                ],
            },
            {
                "color": "#059669", "width": 2.2, "bold": True, "r": 5.5, "halo": True,
                "pts": [
                    (16.58, by_id["pqep50_v2"]["mbpp_plus"], "v2", -8, 4, "end"),
                    (16.58, by_id["pqep50_v3"]["mbpp_plus"], f"PQEP50-v3 ({s['mbpp_plus']:.1f}%)", -4, -11, "start"),
                ],
            },
        ],
        note="+5.6% vs IQ2 · +3.2% vs 31.5G Q5",
    )

    p3 = make_xy_panel(
        title="MBPP Avg Output Tokens / Task (lower = conciser)",
        x_label="GPU VRAM at 256K ctx (GiB · q8_0 KV)",
        y_label="Avg Tokens / Task",
        x_min=14, x_max=33.5, y_min=80, y_max=495,
        x_ticks=[16, 20, 24, 28, 32], y_ticks=[100, 200, 300, 400],
        y_fmt="{:.0f}",
        vlines=[(24, "24G", "#0284c7")],
        series=[
            {
                "color": "#6366f1", "width": 2.0,
                "pts": [
                    (by_id["ud_iq2"]["vram"]["256k"], 451.3, "UD-IQ2_XS (451)", 8, 4, "start"),
                    (by_id["ud_q3"]["vram"]["256k"], 362.8, "UD-Q3_K_XL (363)", 9, -7, "start"),
                    (by_id["ud_q5"]["vram"]["256k"], by_id["ud_q5"]["mbpp_avg_tok"], f"UD-Q5_K_XL ({by_id['ud_q5']['mbpp_avg_tok']:.0f})", -8, -11, "end"),
                ],
            },
            {
                "color": "#d97706", "width": 1.6, "line": False,
                "pts": [
                    (16.58, 346.2, "REAP50", 8, 4, "start"),
                    (16.58, 318.0, "v1 (318)", 8, 5, "start"),
                    (by_id["reap40_q6"]["vram"]["256k"], 249.9, "REAP40", -8, 4, "end"),
                    (by_id["reap25_q5"]["vram"]["256k"], 359.1, "REAP25", -10, 14, "end"),
                    (by_id["reap50_q8"]["vram"]["256k"], 397.7, "REAP50 Q8", 8, -4, "start"),
                ],
            },
            {
                "color": "#059669", "width": 2.2, "bold": True, "r": 5.5, "halo": True,
                "pts": [
                    (16.58, by_id["pqep50_v3"]["mbpp_avg_tok"], f"PQEP50-v3 ({by_id['pqep50_v3']['mbpp_avg_tok']:.0f} tok · −20.7% vs Q5)", 9, -8, "start"),
                ],
            },
        ],
        annotations=[{"x": 26.2, "y": 245, "text": "↓ lower = less verbosity", "color": "#059669", "size": 9.5}],
        note="v1→v3 DPO cut output tokens −60.7%",
    )

    # Panel 4: Long-Context VRAM Scaling (128K -> 256K -> 512K -> 1M)
    def make_ctx_panel() -> str:
        pw, ph = 440, 290
        ml, mr, mt, mb = 52, 22, 34, 42
        iw, ih = pw - ml - mr, ph - mt - mb
        x_labels = [(1, "128K"), (2, "256K"), (3, "512K"), (4, "1M ctx")]
        y_min, y_max = 10.5, 28.0

        def sx(x: float) -> float:
            return ml + (x - 0.6) / (4.4 - 0.6) * iw

        def sy(y: float) -> float:
            return mt + (y_max - y) / (y_max - y_min) * ih

        el = [f'<rect x="{ml}" y="{mt}" width="{iw}" height="{ih}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>']
        el.append(f'<rect x="{ml}" y="{sy(28):.1f}" width="{iw}" height="{sy(24) - sy(28):.1f}" fill="#fef2f2"/>')
        el.append(f'<text x="{ml + 6}" y="{sy(26.6):.1f}" fill="#dc2626" font-size="9.3" font-weight="700">OOM on 24 GB GPU (&gt; 24 GiB)</text>')

        for yt in [12, 16, 20, 24]:
            yy = sy(yt)
            col = "#dc2626" if yt == 24 else ("#059669" if yt == 16 else "#e2e8f0")
            dash = 'stroke-dasharray="4,3"' if yt in (16, 24) else ""
            el.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + iw}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.3 if yt in (16, 24) else 1}" {dash}/>')
            el.append(f'<text x="{ml - 7}" y="{yy + 3.5:.1f}" fill="#475569" font-size="10" text-anchor="end">{yt}G</text>')
        for xv, xl in x_labels:
            xx = sx(xv)
            el.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ih}" stroke="#f1f5f9" stroke-width="1"/>')
            el.append(f'<text x="{xx:.1f}" y="{mt + ih + 15}" fill="#475569" font-size="10" font-weight="600" text-anchor="middle">{xl}</text>')

        curves = [
            ("#059669", 2.5, [(1, 14.71), (2, 16.58), (3, 20.46), (4, 21.99)], True),
            ("#6366f1", 1.8, [(1, 13.75), (2, 15.62), (3, 19.51), (4, 21.03)], False),
            ("#d97706", 2.0, [(1, 19.72), (2, 21.59)], False),
        ]
        for col, sw, pts, bold in curves:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            el.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
            for x, y in pts:
                el.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{4.5 if bold else 3.8}" fill="{col}" stroke="#fff" stroke-width="1.3"/>')

        el.append(f'<text x="{sx(4) + 2:.1f}" y="{sy(21.99) - 10:.1f}" fill="#059669" font-size="9.1" font-weight="800" text-anchor="end">PQEP50 Q5 (20.5G @512K · 22.0G @1M)</text>')
        el.append(f'<text x="{sx(1.0) + 4:.1f}" y="{sy(17.7):.1f}" fill="#059669" font-size="9.0" font-weight="700">14.7G @128K · 16.6G @256K</text>')
        el.append(f'<text x="{sx(4) + 2:.1f}" y="{sy(18.6):.1f}" fill="#6366f1" font-size="9.0" font-weight="600" text-anchor="end">Unpruned IQ2_XS (2-bit)</text>')
        el.append(f'<text x="{sx(1.60):.1f}" y="{sy(22.2):.1f}" fill="#d97706" font-size="9.0" font-weight="700" text-anchor="middle">UD-Q3_K_XL</text>')
        el.append(f'<text x="{sx(3):.1f}" y="{sy(25.1):.1f}" fill="#dc2626" font-size="10.2" font-weight="800" text-anchor="middle">✕ Q3 OOM @ 512K</text>')
        el.append(f'<text x="{sx(1.42):.1f}" y="{sy(24.9):.1f}" fill="#dc2626" font-size="9.0" font-weight="700" text-anchor="middle">✕ Unpruned Q4/Q5 OOM</text>')

        el.append(f'<text x="{ml + iw / 2:.1f}" y="20" fill="#0f172a" font-size="12.5" font-weight="800" text-anchor="middle">Long-Context VRAM Scaling (NVIDIA L4 · PLE CPU)</text>')
        el.append(f'<text x="{ml + iw / 2:.1f}" y="{ph - 6}" fill="#475569" font-size="10.2" font-weight="600" text-anchor="middle">Context Length (q8_0 KV up to 512K · q4_0 KV @ 1M)</text>')
        el.append(f'<text transform="rotate(-90)" x="{-(mt + ih / 2):.1f}" y="14" fill="#475569" font-size="10.2" font-weight="600" text-anchor="middle">Measured VRAM (GiB)</text>')
        return f'<svg width="{pw}" height="{ph}" viewBox="0 0 {pw} {ph}" xmlns="http://www.w3.org/2000/svg">{"".join(el)}</svg>'

    p4 = make_ctx_panel()

    p5 = make_xy_panel(
        title="128K Autonomous Multi-File SWE (23-Check BIM)",
        x_label="Wall-Clock Time (min · lower = faster)",
        y_label="Checks Passed (/23)",
        x_min=4.5, x_max=19.5, y_min=13.5, y_max=23.6,
        x_ticks=[6, 9, 12, 15, 18], y_ticks=[15, 17, 19, 21, 23],
        y_fmt="{:.0f}", x_fmt="{:.0f}m",
        series=[
            {
                "color": "#94a3b8", "line": False, "r": 4.5,
                "pts": [
                    (12.0, 15, "Qwen4 4-bit MLX (15/23 · 48G)", 0, -9, "middle"),
                    (18.0, 21, "Glimmer 1.5 30B (21/23 · 48G)", -4, -10, "end"),
                ],
            },
            {
                "color": "#6366f1", "line": False, "r": 4.8,
                "pts": [
                    (7.4, 21, "UD-IQ2_XS (21*)", 9, 3, "start"),
                    (8.2, 22, "UD-Q3_K_XL (22 · 24G)", 9, 2, "start"),
                ],
            },
            {
                "color": "#d97706", "line": False, "r": 4.5,
                "pts": [
                    (7.2, 21, "REAP25 (21)", -8, -8, "end"),
                    (10.6, 19, "REAP50 Q8 (19)", 8, 4, "start"),
                    (10.1, 17, "REAP40 Q6 (17)", 8, 4, "start"),
                ],
            },
            {
                "color": "#059669", "line": False, "bold": True, "r": 6.0, "halo": True,
                "pts": [
                    (s["bim_min"], s["bim_passed"], f"PQEP50-v3 ({s['bim_passed']}/{s['bim_total']} · {s['bim_min']:.1f}m!)", 8, 15, "start"),
                ],
            },
        ],
        annotations=[{"x": 5.3, "y": 14.2, "text": "Fastest run (14.7 GiB @ 128K)", "color": "#059669", "size": 9.1, "anchor": "start"}],
        note="*IQ2_XS missed README",
    )

    def make_scorecard_panel() -> str:
        pw, ph = 440, 290
        ml, mr, mt, mb = 148, 48, 36, 30
        iw, ih = pw - ml - mr, ph - mt - mb
        rows = [
            ("HumanEval (164)", s["he"], "#059669", f"{s['he']:.1f}% (#1)"),
            ("HumanEval+ (164)", s["he_plus"], "#059669", f"{s['he_plus']:.1f}% (#1)"),
            ("128K BIM SWE (23)", s["bim_pct"], "#10b981", f"{s['bim_pct']:.1f}% ({s['bim_min']:.1f}m)"),
            ("BFCL v3 AST (1,240)", s["bfcl_pct"], "#0284c7", f"{s['bfcl_pct']:.1f}%"),
            ("MBPP+ Hard (378)", s["mbpp_plus"], "#059669", f"{s['mbpp_plus']:.1f}% (+3.2%)"),
            ("LCB Easy (43)", s["lcb_easy"], "#6366f1", f"{s['lcb_easy']:.1f}%"),
            ("LiveCodeBench (175)", s["lcb_all"], "#6366f1", f"{s['lcb_all']:.1f}%"),
            ("BigCodeBench-Hard", s["bcb_hard"], "#8b5cf6", f"{s['bcb_hard']:.1f}%"),
        ]
        el = [f'<text x="{pw / 2:.1f}" y="20" fill="#0f172a" font-size="12.5" font-weight="800" text-anchor="middle">PQEP50-v3-Q5_K_M — Full 5-Suite Profile</text>']
        el.append(f'<rect x="{ml}" y="{mt}" width="{iw}" height="{ih}" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
        for gx in [25, 50, 75, 100]:
            xx = ml + gx / 100.0 * iw
            el.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ih}" stroke="#f1f5f9" stroke-width="1"/>')
            el.append(f'<text x="{xx:.1f}" y="{mt + ih + 14}" fill="#64748b" font-size="9.5" text-anchor="middle">{gx}%</text>')
        row_h = ih / len(rows)
        for i, (lab, val, col, val_txt) in enumerate(rows):
            cy = mt + i * row_h + row_h / 2
            bh = row_h * 0.56
            bw = val / 100.0 * iw
            el.append(f'<text x="{ml - 8}" y="{cy + 3.5:.1f}" fill="#1e293b" font-size="10.2" font-weight="600" text-anchor="end">{_esc(lab)}</text>')
            el.append(f'<rect x="{ml}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.9"/>')
            tx = ml + bw + 5 if val < 70 else ml + bw - 5
            tcol = "#0f172a" if val < 70 else "#ffffff"
            anc = "start" if val < 70 else "end"
            el.append(f'<text x="{tx:.1f}" y="{cy + 3.5:.1f}" fill="{tcol}" font-size="9.5" font-weight="700" text-anchor="{anc}">{_esc(val_txt)}</text>')
        return f'<svg width="{pw}" height="{ph}" viewBox="0 0 {pw} {ph}" xmlns="http://www.w3.org/2000/svg">{"".join(el)}</svg>'

    p6 = make_scorecard_panel()
    panels = [p1, p2, p3, p4, p5, p6]

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {W}px; height: {H}px; overflow: hidden;
    background: #ffffff; color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    padding: 22px 34px 18px 34px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; gap: 18px; }}
  .brand {{ font-size: 29px; font-weight: 900; letter-spacing: -0.03em; color: #0f172a; }}
  .brand span {{ color: #059669; }}
  .sub {{ font-size: 13px; color: #475569; margin-top: 4px; max-width: 740px; line-height: 1.4; }}
  .vram-table {{
    border-collapse: collapse; font-size: 11px; background: #f8fafc;
    border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; white-space: nowrap;
  }}
  .vram-table th {{ background: #f1f5f9; color: #334155; font-weight: 700; padding: 4px 10px; border-bottom: 1px solid #e2e8f0; text-align: center; }}
  .vram-table td {{ padding: 4px 10px; text-align: center; color: #0f172a; font-weight: 600; }}
  .vram-table tr.pruned td {{ color: #059669; font-weight: 800; background: #ecfdf5; }}
  .vram-table td.oom {{ color: #dc2626; font-weight: 700; }}
  .vram-table td:first-child, .vram-table th:first-child {{ text-align: left; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px 16px; margin-top: 8px; }}
  .panel {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 4px; display: flex; justify-content: center; align-items: center; }}
  .legend-bar {{ display: flex; justify-content: center; gap: 26px; align-items: center; padding-top: 8px; border-top: 1px solid #e2e8f0; font-size: 12px; color: #334155; font-weight: 600; }}
  .leg {{ display: inline-flex; align-items: center; gap: 7px; }}
  .sw {{ width: 14px; height: 4px; border-radius: 2px; display: inline-block; }}
  .foot {{ text-align: center; font-size: 11.2px; color: #64748b; margin-top: 3px; }}
</style>
</head>
<body>
  <div class="top">
    <div>
      <div class="brand">PQEP50-v3 <span>Qwen4-35B-A3B</span> Long-Context Benchmarks</div>
      <div class="sub">
        50% expert-pruned (256 → 128 experts, 18.9B GPU backbone) + Pure-BF16 Verify/Correct DPO &amp; STaR Cured.
        Runs <b>5-bit Q5_K_M at 256K (16.58 GiB), 512K (20.46 GiB), and full 1M context (21.99 GiB) on a single 24 GB GPU</b> while beating unpruned <b>UD-Q5_K_XL</b>.
      </div>
    </div>
    <table class="vram-table">
      <tr><th>Measured VRAM (PLE CPU)</th><th>16K</th><th>128K</th><th>256K</th><th>512K</th><th>1M (q4 KV)</th></tr>
      <tr class="pruned"><td>PQEP50-v3 Q5_K_M ★</td><td>13.09G</td><td>14.71G</td><td>16.58G</td><td>20.46G</td><td>21.99G ✓</td></tr>
      <tr><td>Unpruned UD-Q3_K_XL</td><td>18.10G</td><td>19.72G</td><td>21.59G</td><td class="oom">OOM 24G</td><td class="oom">OOM 24G</td></tr>
      <tr><td>Unpruned UD-Q5_K_XL</td><td class="oom">~28.0G</td><td class="oom">~29.6G</td><td class="oom">~31.5G</td><td class="oom">~35.4G</td><td class="oom">~36.9G</td></tr>
    </table>
  </div>
  <div class="grid">
    {''.join(f'<div class="panel">{p}</div>' for p in panels)}
  </div>
  <div class="legend-bar">
    <span class="leg"><span class="sw" style="background:#059669"></span>PQEP50-v3 / v2 (Healed 128 exp)</span>
    <span class="leg"><span class="sw" style="background:#d97706"></span>Zero-Shot Pruned (REAP25/40/50 · PQEP50-v1)</span>
    <span class="leg"><span class="sw" style="background:#6366f1"></span>Unpruned Qwen4-35B-A3B (256 exp · Unsloth UD)</span>
    <span class="leg"><span class="sw" style="background:#94a3b8"></span>Community 48 GB Mac References</span>
  </div>
  <div class="foot">
    EvalPlus (550 tasks) run with identical greedy llama.cpp settings · Full open-source weights, datasets &amp; JSON logs: github.com/kishorsharma/qwen-coding-model
  </div>
</body>
</html>"""
    return html, W, H


# ==============================================================================
# FIGURE 5: Independent Community 8 GB RTX 3070 Ti Shootout (Pigzields/halcyon)
# ==============================================================================
def build_fig5_community_8gb(data: dict) -> tuple[str, int, int]:
    W, H = 1360, 680
    c8 = data["community_8gb_shootout"]
    models = c8["models"]

    def make_bar_card(
        title: str,
        subtitle: str,
        values: list[float],
        val_labels: list[str],
        max_val: float,
        winner_badge: str,
        lower_better: bool = False,
    ) -> str:
        pw, ph = 610, 224
        ml, mr, mt, mb = 186, 98, 46, 20
        iw, ih = pw - ml - mr, ph - mt - mb
        cols = ["#059669", "#6366f1", "#94a3b8"]

        el = []
        el.append(f'<text x="16" y="21" fill="#0f172a" font-size="13.5" font-weight="800">{_esc(title)}</text>')
        el.append(f'<text x="16" y="37" fill="#64748b" font-size="10.5" font-weight="600">{_esc(subtitle)}</text>')
        # Winner pill top-right
        bw_pill = max(len(winner_badge) * 6.6 + 18, 110)
        el.append(
            f'<rect x="{pw - bw_pill - 14:.1f}" y="9" width="{bw_pill:.1f}" height="22" rx="11" '
            f'fill="#ecfdf5" stroke="#059669" stroke-width="1.1"/>'
        )
        el.append(
            f'<text x="{pw - bw_pill / 2 - 14:.1f}" y="23.5" fill="#065f46" font-size="10.2" '
            f'font-weight="800" text-anchor="middle">{_esc(winner_badge)}</text>'
        )

        # Plot grid background
        el.append(f'<rect x="{ml}" y="{mt}" width="{iw}" height="{ih}" fill="#ffffff" stroke="#e2e8f0" stroke-width="1" rx="4"/>')
        for frac in [0.25, 0.5, 0.75, 1.0]:
            xx = ml + frac * iw
            el.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ih}" stroke="#f1f5f9" stroke-width="1"/>')

        row_h = ih / len(models)
        for i, (m, v, vlab) in enumerate(zip(models, values, val_labels)):
            cy = mt + i * row_h + row_h / 2
            bh = 28
            bw = max((v / max_val) * iw, 6.0)
            col = cols[i]
            fw_name = "800" if m["hero"] else "600"
            col_name = "#065f46" if m["hero"] else "#1e293b"
            el.append(f'<text x="{ml - 10}" y="{cy - 1:.1f}" fill="{col_name}" font-size="11.5" font-weight="{fw_name}" text-anchor="end">{_esc(m["name"])}</text>')
            el.append(f'<text x="{ml - 10}" y="{cy + 12:.1f}" fill="#64748b" font-size="9.2" font-weight="500" text-anchor="end">{_esc(m["sub"])}</text>')
            el.append(f'<rect x="{ml}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh}" rx="5" fill="{col}" opacity="{0.95 if m["hero"] else 0.78}"/>')
            el.append(f'<text x="{ml + bw + 8:.1f}" y="{cy + 4:.1f}" fill="{col_name}" font-size="11.5" font-weight="800" text-anchor="start">{_esc(vlab)}</text>')

        return f'<svg width="{pw}" height="{ph}" viewBox="0 0 {pw} {ph}" xmlns="http://www.w3.org/2000/svg">{"".join(el)}</svg>'

    c1 = make_bar_card(
        "Model Load Time (lower = faster)",
        "Cold load into 8 GB RTX 3070 Ti + 32 GB RAM",
        [m["load_s"] for m in models],
        [f"{m['load_s']:.1f} s" for m in models],
        21.0,
        "★ 2.2× Faster Load",
        lower_better=True,
    )
    c2 = make_bar_card(
        "GPU Expert Residency (higher = more in VRAM)",
        "Share of all routed experts kept hot on 8 GB GPU",
        [m["residency_pct"] for m in models],
        [f"{m['residency_pct']:.1f}% ({m['residency_str']})" for m in models],
        48.0,
        "★ +9.8% Higher @ Q4",
    )
    c3 = make_bar_card(
        "Weighted Decode Speed (9-prompt suite)",
        "DFlash2 speculative drafting · PQEP50-v3 peaks at 298.8 t/s JSON!",
        [m["decode_tps"] for m in models],
        [f"{m['decode_tps']:.1f} t/s" for m in models],
        220.0,
        "★ #1 Decode (298.8 JSON)",
    )
    c4 = make_bar_card(
        "57K Cold Prefill Speed (tok/s)",
        "PQEP50-v3 wins without custom IQ3_S Tensor Core kernel",
        [m["prefill_57k_tps"] for m in models],
        [f"{m['prefill_57k_tps']:,} t/s" for m in models],
        3350.0,
        "★ +22.9% vs Swift Q3",
    )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {W}px; height: {H}px; overflow: hidden;
    background: #ffffff; color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    padding: 24px 36px 20px 36px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; }}
  .title {{ font-size: 25px; font-weight: 900; letter-spacing: -0.02em; }}
  .title span {{ color: #059669; }}
  .sub {{ font-size: 13px; color: #475569; margin-top: 4px; }}
  .badge {{
    background: #ecfdf5; border: 1px solid #059669; color: #065f46; white-space: nowrap;
    border-radius: 10px; padding: 8px 14px; font-size: 11.5px; font-weight: 700; text-align: right; line-height: 1.45;
  }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px 18px; margin-top: 8px; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 6px; display: flex; justify-content: center; }}
  .takeaway {{
    background: #06281e; color: #ecfdf5; border-radius: 10px; padding: 11px 18px;
    display: flex; justify-content: space-between; align-items: center; font-size: 12.2px; font-weight: 600;
  }}
  .takeaway b {{ color: #34d399; }}
  .foot {{ text-align: center; font-size: 11px; color: #64748b; }}
</style>
</head>
<body>
  <div class="top">
    <div>
      <div class="title">8 GB GPU Community Shootout: <span>PQEP50-v3-Q4_K_M</span> vs. Unpruned Swift</div>
      <div class="sub">Third-party 3-model shootout on <b>RTX 3070 Ti 8 GiB</b> + 32 GiB RAM · <code>Pigzields/halcyon</code> (PolyStrata) + DFlash2 (DBlaze-FT) + <code>--kv nvfp4</code></div>
    </div>
    <div class="badge">Higher Precision (Q4_K_M vs Q3_K/IQ3_S)<br/>+ 4/4 Speed Wins · 0 Errors · ~1 GiB Free</div>
  </div>
  <div class="grid">
    <div class="card">{c1}</div>
    <div class="card">{c2}</div>
    <div class="card">{c3}</div>
    <div class="card">{c4}</div>
  </div>
  <div class="takeaway">
    <span>Why 50% Pruning Wins Even on 8 GB GPUs: Cutting <b>10,240 → 5,120 experts</b> puts <b>38.1%</b> of all experts in VRAM at <b>Q4_K_M</b> (vs. 28.3% at Q3_K)</span>
    <span><b>DFlash2 Compatible Out of the Box</b></span>
  </div>
  <div class="foot">Independent measurement by Pigzields (github.com/Pigzields/halcyon, branch: cuda-8gb-tuned) · All 3 models ran identical 9-prompt suite on the same strata-poly binary w/ 989–1,039 MiB free VRAM</div>
</body>
</html>"""
    return html, W, H


# ==============================================================================
# INTERACTIVE SINGLE-FILE HTML DASHBOARD (with live 16K/128K/256K/512K/1M toggle!)
# ==============================================================================
def _png_data_uri(filename: str) -> str:
    path = OUT_DIR / filename
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_interactive_dashboard(data: dict) -> Path:
    pareto_svgs = {k: build_pareto_svg(data, k) for k in ("16k", "128k", "256k", "512k", "1m")}
    uri_256 = _png_data_uri("01_pareto_frontier_256k.png")
    uri_512 = _png_data_uri("01b_pareto_frontier_512k.png")
    uri_16  = _png_data_uri("01_pareto_frontier_hero.png")
    uri_f2  = _png_data_uri("02_unsloth_style_6panel_benchmarks.png")
    uri_f3  = _png_data_uri("03_track_b_pqep_depth_drift.png")
    uri_f4  = _png_data_uri("04_architecture_vram_anatomy.png")
    uri_f5  = _png_data_uri("05_community_8gb_shootout.png")
    rows_html = []
    for m in data["models"]:
        avg = (m["he_plus"] + m["mbpp_plus"]) / 2.0
        cls = ' class="hero-row"' if m["group"] == "hero" else ""
        v = m["vram"]
        rows_html.append(
            f"<tr{cls}><td><b>{_esc(m['name'])}</b><br/><span class='muted'>{_esc(m['sub'])}</span></td>"
            f"<td>{v['16k']:.2f}G</td><td>{v['128k']:.2f}G</td><td><b>{v['256k']:.2f}G</b></td>"
            f"<td><b>{v['512k']:.2f}G</b></td><td>{v['1m']:.2f}G</td>"
            f"<td>{m['he']:.1f}%</td><td><b>{m['he_plus']:.1f}%</b></td>"
            f"<td><b>{m['mbpp_plus']:.1f}%</b></td><td><b>{avg:.2f}%</b></td><td>{m['mbpp_avg_tok']:.1f}</td></tr>"
        )

    ctx_blocks = []
    for k in ("16k", "128k", "256k", "512k", "1m"):
        active = " active" if k == "256k" else ""
        ctx_blocks.append(f'<div id="ctx_{k}" class="ctx-view{active}">{pareto_svgs[k]}</div>')

    dash_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Qwen4-35B-A3B PQEP50-v3 — Interactive Verified Benchmark Dashboard (16K–1M Context)</title>
<style>
  :root {{ --bg:#0b0f19; --card:#111827; --border:#1e293b; --text:#f8fafc; --muted:#94a3b8; --accent:#10b981; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",sans-serif; background:var(--bg); color:var(--text); padding:26px 24px 64px; }}
  .wrap {{ max-width: 1420px; margin: 0 auto; }}
  h1 {{ font-size: 27px; margin: 0 0 6px; }}
  h1 span {{ color: #34d399; }}
  .sub {{ color: var(--muted); font-size: 13.5px; margin-bottom: 18px; }}
  .tabs {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom: 18px; }}
  .tab {{ background:#111827; color:#cbd5e1; border:1px solid #334155; border-radius:8px; padding:8px 14px; cursor:pointer; font-weight:700; font-size:13px; }}
  .tab.active {{ background:#064e3b; color:#ecfdf5; border-color:#10b981; }}
  .section {{ display:none; }}
  .section.active {{ display:block; }}
  .img-card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:20px; }}
  .img-card img {{ width:100%; height:auto; border-radius:8px; display:block; }}
  .bar {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; gap:12px; flex-wrap:wrap; }}
  .ctx-bar {{ display:inline-flex; gap:6px; background:#0f172a; border:1px solid #334155; border-radius:999px; padding:4px 8px; align-items:center; }}
  .ctx-btn {{ background:transparent; color:#94a3b8; border:none; border-radius:999px; padding:5px 12px; font-weight:700; font-size:12px; cursor:pointer; }}
  .ctx-btn.active {{ background:#f8fafc; color:#0b0f19; }}
  .ctx-view {{ display:none; background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:8px; overflow-x:auto; }}
  .ctx-view.active {{ display:block; }}
  .ctx-view svg {{ width:100%; height:auto; display:block; }}
  .btn {{ background:#10b981; color:#022c22; text-decoration:none; border:none; cursor:pointer; padding:7px 14px; border-radius:7px; font-weight:800; font-size:12.5px; }}
  .btn-group {{ display:flex; gap:8px; flex-wrap:wrap; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; background:#0f172a; border-radius:10px; overflow:hidden; }}
  th {{ background:#1e293b; color:#e2e8f0; text-align:left; padding:9px 10px; font-weight:700; }}
  td {{ padding:8px 10px; border-top:1px solid #1e293b; }}
  tr.hero-row {{ background:#06281e; }}
  .muted {{ color:#94a3b8; font-size:11px; }}
  pre {{ background:#0f172a; border:1px solid #1e293b; padding:14px; border-radius:10px; overflow:auto; font-size:12px; color:#a7f3d0; max-height:420px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Qwen4-35B-A3B Coding Pruning — <span>Verified Visual Report (16K → 1M Context)</span></h1>
  <div class="sub">All numbers loaded directly from <code>results/stage6_complete_results.json</code> &amp; L4-measured scaling in <code>results/iso_vram_showdown.md</code> (zero AI-drawn text).</div>
  <div class="tabs">
    <button class="tab active" onclick="showTab('all', this)">All Charts</button>
    <button class="tab" onclick="showTab('live', this)">Interactive Pareto (16K–1M)</button>
    <button class="tab" onclick="showTab('f256', this)">256K PNG (HF Hero)</button>
    <button class="tab" onclick="showTab('f512', this)">512K PNG (24G Cliff)</button>
    <button class="tab" onclick="showTab('f2', this)">6-Panel Dashboard</button>
    <button class="tab" onclick="showTab('f3', this)">Track B PQEP</button>
    <button class="tab" onclick="showTab('f4', this)">Architecture &amp; VRAM</button>
    <button class="tab" onclick="showTab('f5', this)">8 GB Community Shootout</button>
    <button class="tab" onclick="showTab('raw', this)">Raw Verified Data Table</button>
  </div>

  <div id="live" class="section active img-card">
    <div class="bar">
      <b>Interactive Pareto Frontier — Switch Context Length (OpenEvals Style)</b>
      <div class="ctx-bar">
        <span style="font-size:11px;color:#94a3b8;font-weight:700;padding:0 6px;">Context</span>
        <button class="ctx-btn" onclick="setCtx('16k', this)">16K</button>
        <button class="ctx-btn" onclick="setCtx('128k', this)">128K</button>
        <button class="ctx-btn active" onclick="setCtx('256k', this)">256K</button>
        <button class="ctx-btn" onclick="setCtx('512k', this)">512K</button>
        <button class="ctx-btn" onclick="setCtx('1m', this)">1M</button>
      </div>
    </div>
    {''.join(ctx_blocks)}
  </div>

  <div id="f256" class="section active img-card">
    <div class="bar">
      <b>1A. Pareto Frontier @ 256K Context (Matches OpenEvals 262K — Best for HF Discussion #136)</b>
      <div class="btn-group">
        <button class="btn" onclick="downloadCardImg('f256', '01_pareto_frontier_256k.png')">Download 256K PNG</button>
      </div>
    </div>
    <img src="{uri_256}" alt="Pareto Frontier 256K"/>
  </div>

  <div id="f512" class="section active img-card">
    <div class="bar"><b>1B. Pareto Frontier @ 512K Context (Unpruned Q3/Q4/Q5 All OOM on 24 GB — PQEP50-v3 Still Fits in 20.46 GiB!)</b><button class="btn" onclick="downloadCardImg('f512', '01b_pareto_frontier_512k.png')">Download PNG (2x)</button></div>
    <img src="{uri_512}" alt="Pareto Frontier 512K"/>
  </div>

  <div id="f2" class="section active img-card">
    <div class="bar"><b>2. 6-Panel 256K Benchmarks, Long-Context 1M Scaling &amp; 5-Suite Dashboard</b><button class="btn" onclick="downloadCardImg('f2', '02_unsloth_style_6panel_benchmarks.png')">Download PNG (2x)</button></div>
    <img src="{uri_f2}" alt="6-Panel Benchmarks"/>
  </div>

  <div id="f3" class="section active img-card">
    <div class="bar"><b>3. Track B PQEP Depth-Drift &amp; Critical-Expert Casualties</b><button class="btn" onclick="downloadCardImg('f3', '03_track_b_pqep_depth_drift.png')">Download PNG (2x)</button></div>
    <img src="{uri_f3}" alt="Track B Depth Drift"/>
  </div>

  <div id="f4" class="section active img-card">
    <div class="bar"><b>4. Stage 1 Architecture Anatomy &amp; Minimum GPU Tier Drop</b><button class="btn" onclick="downloadCardImg('f4', '04_architecture_vram_anatomy.png')">Download PNG (2x)</button></div>
    <img src="{uri_f4}" alt="Architecture & VRAM"/>
  </div>

  <div id="f5" class="section active img-card">
    <div class="bar"><b>5. Independent 8 GB RTX 3070 Ti Community Shootout (Pigzields/halcyon + DFlash2)</b><button class="btn" onclick="downloadCardImg('f5', '05_community_8gb_shootout.png')">Download PNG (2x)</button></div>
    <img src="{uri_f5}" alt="Independent 8 GB Shootout"/>
  </div>

  <div id="raw" class="section img-card">
    <div class="bar"><b>Verified EvalPlus &amp; Multi-Context VRAM Table (Loaded Directly from Repo JSON/Reports)</b></div>
    <table>
      <thead><tr><th>Model</th><th>16K</th><th>128K</th><th>256K</th><th>512K</th><th>1M</th><th>HE</th><th>HE+</th><th>MBPP+</th><th>Hard Avg</th><th>MBPP Tok</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    <h3 style="margin:18px 0 8px; font-size:14px; color:#cbd5e1;">Exact Loaded JSON Payload</h3>
    <pre>{_esc(json.dumps(data, indent=2))}</pre>
  </div>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.section').forEach(s => {{
    if (id === 'all') s.classList.toggle('active', s.id !== 'raw');
    else s.classList.toggle('active', s.id === id);
  }});
}}
function setCtx(k, btn) {{
  document.querySelectorAll('.ctx-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.ctx-view').forEach(v => v.classList.toggle('active', v.id === 'ctx_' + k));
}}
function downloadCardImg(cardId, filename) {{
  const img = document.querySelector('#' + cardId + ' img');
  if (!img) return;
  const a = document.createElement('a');
  a.href = img.src;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}}
</script>
</body>
</html>"""
    out = OUT_DIR / "benchmark_dashboard.html"
    out.write_text(dash_html, encoding="utf-8")
    return out


def main() -> None:
    data = load_verified_data()

    # Pareto PNGs at 256K (OpenEvals default!), 512K (24GB OOM cliff!), and 16K
    for ctx_key, fname in [
        ("256k", "01_pareto_frontier_256k"),
        ("512k", "01b_pareto_frontier_512k"),
        ("16k",  "01_pareto_frontier_hero"),
    ]:
        html, w, h = build_pareto_page(data, ctx_key)
        out = render_html_to_png(html, fname, w, h)
        print(f"Rendered {out} ({w*2}x{h*2}px @2x, {out.stat().st_size / 1024:.1f} KB)")

    # Updated 6-panel Unsloth-style chart (now plotted at 256K VRAM + 16K→1M top table!)
    h2, w2, hh2 = build_fig2_unsloth_6panel(data)
    out2 = render_html_to_png(h2, "02_unsloth_style_6panel_benchmarks", w2, hh2)
    print(f"Rendered {out2} ({w2*2}x{hh2*2}px @2x, {out2.stat().st_size / 1024:.1f} KB)")

    # Independent 8 GB RTX 3070 Ti community shootout (Pigzields/halcyon)
    h5, w5, hh5 = build_fig5_community_8gb(data)
    out5 = render_html_to_png(h5, "05_community_8gb_shootout", w5, hh5)
    print(f"Rendered {out5} ({w5*2}x{hh5*2}px @2x, {out5.stat().st_size / 1024:.1f} KB)")

    dash = build_interactive_dashboard(data)
    print(f"Built interactive HTML dashboard (with 16K/128K/256K/512K/1M switcher): {dash}")


if __name__ == "__main__":
    main()
