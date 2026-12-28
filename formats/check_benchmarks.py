#!/usr/bin/env python3
"""Generate and verify tables and links in formats/ against archived JSON data.

Usage:
  python3 formats/check_benchmarks.py --check   # verify tables, metrics, and Markdown links
  python3 formats/check_benchmarks.py --update  # regenerate marked tables in formats/BENCHMARKS.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

FORMATS_DIR = Path(__file__).resolve().parent
DATA_DIR = FORMATS_DIR / "data"
BENCHMARKS_MD = FORMATS_DIR / "BENCHMARKS.md"

QWEN3_DISPLAY: dict[str, tuple[str, bool]] = {
    "BF16 Reference": ("**BF16 Reference**", False),
    "GPTQ Smooth+WHT + E8-Warp-4 (4.125b)": ("GPTQ + Smooth+WHT + `E8-Warp-4`", True),
    "NOVEL Smooth+WHT + E8-Warp-4": ("RTN + Smooth+WHT + `E8-Warp-4`", False),
    "GPTQ Smooth+WHT + 1MAD-Warp 3b (3.06b)": ("GPTQ + Smooth+WHT + `1MAD-Warp 3b`", True),
    "NOVEL Smooth+WHT + Had-Cubic4": ("RTN + Smooth+WHT + `Had-Cubic4`", False),
    "GPTQ Hybrid (Attn E8-4b + MLP E8-3b)": ("GPTQ Hybrid (`Attn E8-4b + MLP E8-3b`)", True),
    "NVFP4 (E2M1 g16 E4M3, raw)": ("*Baseline* `NVFP4` (E2M1 g16 E4M3, raw)", False),
    "NOVEL WHT + E8-Warp-4 (g64 E4M3)": ("RTN + WHT + `E8-Warp-4` *(no Smooth)*", False),
    "Smooth+WHT + MXFP4 (g32 E8M0)": ("Smooth+WHT + `MXFP4` (g32 E8M0)", False),
    "GPTQ Smooth+WHT + E8-Warp-3 (3.125b)": ("GPTQ + Smooth+WHT + `E8-Warp-3`", True),
    "Q4_0 (INT4 g32 FP16, raw)": ("*Baseline* `Q4_0` (INT4 g32 FP16, raw)", False),
    "NOVEL Smooth+WHT + 1MAD-Warp 3b": ("RTN + Smooth+WHT + `1MAD-Warp 3b`", False),
    "GPTQ Smooth+WHT + SP-RIG-Poly5 2.5b": ("GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.5b`", True),
    "Smooth+WHT + QTIP-1MAD 3b (L12)": ("RTN + Smooth+WHT + `QTIP-1MAD 3b` (L12)", False),
    "NOVEL Smooth+WHT + SP-RIG-2D 3.0b": ("RTN + Smooth+WHT + `SP-RIG-2D 3.0b`", False),
    "NOVEL Hybrid (Attn E8-4b + MLP E8-3b)": ("RTN Hybrid (`Attn E8-4b + MLP E8-3b`)", False),
    "MXFP4 (E2M1 g32 E8M0, raw)": ("*Baseline* `MXFP4` (E2M1 g32 E8M0, raw)", False),
    "GPTQ Hybrid (Attn E8-3b + MLP SP-Poly5 2.0b)": ("GPTQ Hybrid (`Attn E8-3b + MLP SP-Poly5 2.0b`)", True),
    "NOVEL Smooth+WHT + E8-Warp-3": ("RTN + Smooth+WHT + `E8-Warp-3`", False),
    "NOVEL Hybrid (Attn E8-3b + MLP SP-RIG 2.5b)": ("RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.5b`)", False),
    "GPTQ Smooth+WHT + SP-RIG-Poly5 2.0b": ("GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.0b`", True),
    "WHT + QTIP-1MAD 3b (L12 g128)": ("RTN + WHT + `QTIP-1MAD 3b` *(no Smooth)*", False),
    "NOVEL Smooth+WHT + SP-RIG-2D 2.5b": ("RTN + Smooth+WHT + `SP-RIG-2D 2.5b` (Rat2)", False),
    "RTN Smooth+WHT + SP-RIG-Poly5 2.5b": ("RTN + Smooth+WHT + `SP-RIG-Poly5 2.5b`", False),
    "NOVEL Sal2%+Smooth+WHT SP-RIG 2.0b": ("RTN + Salient2% + Smooth+WHT + `SP-RIG 2.0b`", False),
    "NOVEL Hybrid (Attn E8-3b + MLP SP-RIG 2.0b)": ("RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.0b`)", False),
    "NOVEL WHT + E8-Warp-3 (g64 E4M3)": ("RTN + WHT + `E8-Warp-3` *(no Smooth)*", False),
    "NOVEL Smooth+WHT + SP-RIG-2D 2.0b": ("RTN + Smooth+WHT + `SP-RIG-2D 2.0b` (Rat2)", False),
    "RTN Smooth+WHT + SP-RIG-Poly5 2.0b": ("RTN + Smooth+WHT + `SP-RIG-Poly5 2.0b`", False),
    "NOVEL Smooth+WHT + TriWarp-2D 2.0b": ("RTN + Smooth+WHT + `TriWarp-2D 2.0b`", False),
    "Smooth+WHT + QTIP-1MAD 2b (L12)": ("RTN + Smooth+WHT + `QTIP-1MAD 2b` (L12)", False),
    "Q3_0 (INT3 g32 FP16, raw)": ("*Baseline* `Q3_0` (INT3 g32 FP16, raw)", False),
    "GPTQ Smooth+WHT + SP-RIG-Poly5 1.5b": ("GPTQ + Smooth+WHT + `SP-RIG-Poly5 1.5b`", True),
    "NOVEL Smooth+WHT + E8-Warp-2": ("RTN + Smooth+WHT + `E8-Warp-2`", False),
    "NOVEL Smooth+WHT + SP-RIG-2D 1.5b": ("RTN + Smooth+WHT + `SP-RIG-2D 1.5b`", False),
    "WHT + QTIP-1MAD 2b (L12 g128)": ("RTN + WHT + `QTIP-1MAD 2b` *(no Smooth)*", False),
    "NOVEL WHT + SP-RIG-2D 2.0b (L12)": ("RTN + WHT + `SP-RIG-2D 2.0b` *(no Smooth)*", False),
}


def load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def render_qwen3_table() -> str:
    rows = load_json("qwen3_eval_results.json") + load_json("qwen3_gptq_results.json")
    rows.sort(key=lambda r: r["ppl"])

    lines = [
        "| Rank | Format | BPW | PPL | `ΔPPL%` | Top-1 | Top-5 | KL med | KL mean | KL p95 | Quant Time |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rank = 0
    for r in rows:
        name = r["name"]
        label, bold = QWEN3_DISPLAY.get(name, (name, False))
        if name == "BF16 Reference":
            rank_str = "—"
        else:
            rank += 1
            rank_str = str(rank)

        def fmt(val: str) -> str:
            return f"**{val}**" if bold else val

        bpw_s = fmt(f"{r['bpw']:.4f}")
        ppl_s = fmt(f"{r['ppl']:.4f}")
        dppl_s = fmt(f"{r['delta_ppl_pct']:+.2f}%")
        t1_s = fmt(f"{r['top1']:.2f}%")
        t5_s = fmt(f"{r['top5']:.2f}%")
        kl_med_s = fmt(f"{r['kl_med']:.5f}")
        kl_mean_s = fmt(f"{r['kl_mean']:.5f}")
        kl_p95_s = fmt(f"{r['kl_p95']:.5f}")
        lines.append(
            f"| {rank_str} | {fmt(label)} | {bpw_s} | {ppl_s} | {dppl_s} | "
            f"{t1_s} | {t5_s} | {kl_med_s} | {kl_mean_s} | {kl_p95_s} | {r['quant_s']:.1f}s |"
        )
    return "\n".join(lines)


def render_gemv_table() -> str:
    v1 = load_json("loom_bench_results.json")
    v2 = load_json("loom_bench_v2_results.json")
    v1_map = {k["kernel"]: k for k in v1["kernels"]}
    v2_map = {k["kernel"]: k for k in v2["gemv"]}

    q4_v2 = v2_map["v2_q4_0_gemv"]["cold_us"]
    bf16_v2 = v2_map["v2_bf16_gemv"]["cold_us"]

    spec = [
        ("`BF16/FP16`", "bf16_gemv", "v2_bf16_gemv", False),
        ("`Q4_0` (INT4 g32)", "q4_0_gemv", "v2_q4_0_gemv", False),
        ("`MXFP4` (E2M1 g32)", "mxfp4_gemv", None, False),
        ("`E8-Warp-4` (g64 E4M3)", "e8_warp4_gemv", "v2_e8_warp4_gemv", True),
        ("`E8-Warp-3` (g64 E4M3, SoA)", "e8_warp3_gemv", "v2_e8_warp3_gemv", True),
        ("`1MAD-Warp 3b` (SoA)", None, "v2_1mad_warp_3b_gemv", True),
        ("`QTIP-1MAD 2b` (L12 V1)", "trellis_1mad_2b", "v2_1mad_2b_gemv", False),
        ("`SP-RIG-2D 2.0b` (`divf` -> `Poly5`)", "sp_rig_2d_2b", "v2_sp_rig_poly5_2b_gemv", True),
        ("`TriWarp-2D 2.0b` (Zero-SFU)", "triwarp_2d_2b", "v2_triwarp_2b_gemv", True),
        ("`SP-RIG-2D 1.5b` (`divf` -> `Poly5`)", "sp_rig_2d_1p5b_gemv", "v2_sp_rig_poly5_1p5b_gemv", True),
    ]

    lines = [
        "| Kernel | BPW | Size (MB) | `w32` Cold us | `w128` Cold us | `w128` Cold GB/s | `w128` Warm us | `w128` vs `Q4_0` | `w128` vs `BF16` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, k1, k2, bold in spec:
        r1 = v1_map.get(k1) if k1 else None
        r2 = v2_map.get(k2) if k2 else None
        src = r2 or r1
        assert src is not None
        bpw_s = f"{src['bpw']:.4f}"
        sz_s = f"{src['size_mb']:.2f}"
        w32_s = f"{r1['cold_us']:.2f}" if r1 else "—"
        if r2:
            w128_c = f"{r2['cold_us']:.2f}"
            w128_g = f"{r2['cold_gbs']:.2f}"
            w128_w = f"{r2['warm_us']:.2f}"
            vs_q4 = f"{q4_v2 / r2['cold_us']:.2f}×"
            vs_bf = f"{bf16_v2 / r2['cold_us']:.2f}×"
        else:
            w128_c = "—"
            w128_g = f"{r1['cold_gbs']:.2f}*"
            w128_w = f"{r1['warm_us']:.2f}*"
            vs_q4 = f"{r1['speedup_vs_q4_0']:.2f}×*"
            vs_bf = f"{r1['speedup_vs_bf16']:.2f}×*"

        if bold:
            lines.append(
                f"| **{label}** | **{bpw_s}** | **{sz_s}** | {w32_s} | **{w128_c}** | "
                f"{w128_g} | {w128_w} | **{vs_q4}** | **{vs_bf}** |"
            )
        else:
            lines.append(
                f"| {label} | {bpw_s} | {sz_s} | {w32_s} | {w128_c} | "
                f"{w128_g} | {w128_w} | {vs_q4} | {vs_bf} |"
            )

    prep_us = v1["wht64_prep_us"]
    pct_q4 = 100.0 * prep_us / q4_v2
    pct_e83 = 100.0 * prep_us / v2_map["v2_e8_warp3_gemv"]["cold_us"]
    lines.append(
        f"| `wht64_prep` (`K = 8192`) | — | 0.03 | — | **{prep_us:.3f} us** | — | "
        f"{prep_us:.3f} us | *{pct_q4:.2f}% of Q4_0; {pct_e83:.2f}% of E8-3b* | — |"
    )
    return "\n".join(lines)


def render_wmma16_table() -> str:
    v2 = load_json("loom_bench_v2_results.json")
    rows = v2["wmma16"]
    q4_cold = next(r["cold_us"] for r in rows if r["kernel"] == "v2_q4_0_wmma16")
    bf16_cold = next(r["cold_us"] for r in rows if r["kernel"] == "v2_bf16_wmma16")
    labels = {
        "v2_bf16_wmma16": ("`BF16/FP16 WMMA16`", False),
        "v2_q4_0_wmma16": ("`Q4_0 WMMA16`", False),
        "v2_e8_warp4_wmma16": ("`E8-Warp-4 WMMA16`", True),
        "v2_e8_warp3_wmma16": ("`E8-Warp-3 WMMA16`", True),
        "v2_sp_rig_poly5_wmma16": ("`SP-RIG-Poly5 2.0b WMMA16`", True),
    }

    lines = [
        "| Loom WMMA16 Kernel | BPW | Cold us (`ring=3`) | Cold GB/s | Eff. TF/s | Warm us (`ring=1`) | vs `Q4_0` | vs `BF16` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        label, bold = labels[r["kernel"]]
        bpw_s = f"{r['bpw']:.4f}"
        c_s = f"{r['cold_us']:.2f}"
        g_s = f"{r['cold_gbs']:.2f}"
        t_s = f"{r['tflops']:.2f}"
        w_s = f"{r['warm_us']:.2f}"
        vq = f"{q4_cold / r['cold_us']:.2f}×"
        vb = f"{bf16_cold / r['cold_us']:.2f}×"
        if bold:
            lines.append(f"| **{label}** | **{bpw_s}** | **{c_s}** | {g_s} | {t_s} | {w_s} | **{vq}** | **{vb}** |")
        else:
            lines.append(f"| {label} | {bpw_s} | {c_s} | {g_s} | {t_s} | {w_s} | {vq} | {vb} |")
    return "\n".join(lines)


GENERATED_SECTIONS = {
    "qwen3_quality": render_qwen3_table,
    "loom_gemv": render_gemv_table,
    "loom_wmma16": render_wmma16_table,
}


def replace_section(text: str, name: str, body: str) -> str:
    start_tag = f"<!-- BEGIN GENERATED: {name} -->"
    end_tag = f"<!-- END GENERATED: {name} -->"
    pattern = re.compile(re.escape(start_tag) + r".*?" + re.escape(end_tag), re.DOTALL)
    replacement = f"{start_tag}\n{body}\n{end_tag}"
    if not pattern.search(text):
        raise ValueError(f"missing markers {start_tag} .. {end_tag} in {BENCHMARKS_MD}")
    return pattern.sub(replacement, text, count=1)


def check_markdown_links() -> list[str]:
    errors: list[str] = []
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    for md in sorted(FORMATS_DIR.glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target = m.group(2).strip()
            if target.startswith(("http://", "https://", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (md.parent / path_part).resolve()
            if not resolved.exists():
                errors.append(f"{md.name}: broken link target {target!r}")
    return errors


def check_json_files() -> list[str]:
    errors: list[str] = []
    for jf in sorted(DATA_DIR.glob("*.json")):
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"data/{jf.name}: invalid JSON: {exc}")
    return errors


def check_study_and_prose() -> list[str]:
    errors: list[str] = []

    # 1. Verify archived DeepSeek study JSONs appear faithfully in DEEPSEEK_V41_STUDY.md
    study = (FORMATS_DIR / "DEEPSEEK_V41_STUDY.md").read_text(encoding="utf-8")

    wa = load_json("ds41_weight_audit.json")
    for k, vals in wa["dense_summary"].items():
        if f"{vals['mean_snr_db']:.3f}" not in study:
            errors.append(f"DEEPSEEK_V41_STUDY.md: missing dense audit SNR {vals['mean_snr_db']:.3f} for {k}")
    for k, vals in wa["moe_summary"]["late_vq12"].items():
        if "Rat2" in k or "TriWarp" in k:
            continue
        if f"{vals['mean_snr_db']:.3f}" not in study:
            errors.append(f"DEEPSEEK_V41_STUDY.md: missing MoE audit SNR {vals['mean_snr_db']:.3f} for {k}")

    hl = load_json("ds41_halogen_live_results.json")["arms"]
    for arm, vals in hl.items():
        for needle in (
            f"{vals['d0']['mean_decode_tok_s']:.2f}",
            f"{vals['d5']['mean_decode_tok_s']:.2f}",
            f"{vals['d5']['prefill_tok_s']:.1f}",
            f"{vals['logits_vs_stock']['gt_delta_ppl_pct']:+.2f}%",
        ):
            if needle not in study:
                errors.append(f"DEEPSEEK_V41_STUDY.md: missing Phase 1 archived value {needle!r} for {arm}")

    p2 = load_json("ds41_phase2_summary.json")
    for arm, vals in p2.items():
        for needle in (
            f"{vals['d0_tok_s']:.2f}",
            f"{vals['d5_tok_s']:.2f}",
            f"{vals['prefill_tok_s']:.1f}",
            f"{vals['dppl_pct']:+.2f}%",
        ):
            if needle not in study:
                errors.append(f"DEEPSEEK_V41_STUDY.md: missing Phase 2 archived value {needle!r} for {arm}")

    p3 = load_json("ds41_phase3_0250_summary.json")
    for arm, vals in p3.items():
        for needle in (
            f"{vals['d0_tok_s']:.2f}",
            f"{vals['d5_tok_s']:.2f}",
            f"{vals['prefill_tok_s']:.1f}",
            f"{vals['dppl_pct']:+.2f}%",
            f"{vals['stock_ppl']:.4f}",
            f"{vals['arm_ppl']:.4f}",
        ):
            if needle not in study:
                errors.append(f"DEEPSEEK_V41_STUDY.md: missing Phase 3 archived value {needle!r} for {arm}")

    # 2. Guard against previously flagged arithmetic errors re-entering the docs
    for bad_pat, msg in [
        (r"cuts\s+`?ΔPPL`?\s+by\s+`?~3×`?", "E8-Warp-4 GPTQ reduction is 1.81x (8.00% -> 4.41%), not ~3x"),
        (r"-26%.*-41%", "unpaired/inconsistent -26% to -41% TTFT range must not be present"),
        (r"remaining\s+`\+22\.7%`", "must not attribute +22.7% by subtracting percentages over different stock baselines"),
    ]:
        if re.search(bad_pat, study):
            errors.append(f"DEEPSEEK_V41_STUDY.md: {msg}")

    # 3. Verify Salient-2% WHT-64 alignment arithmetic against archived 2.3719 bpw
    ev = {r["name"]: r for r in load_json("qwen3_eval_results.json")}
    sal_bpw = ev["NOVEL Sal2%+Smooth+WHT SP-RIG 2.0b"]["bpw"]
    shapes = [(2048, 1024), (1024, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (3072, 1024), (1024, 3072)]
    tot_p = sum(o * i for o, i in shapes)
    tot_bits = 0.0
    for o, i in shapes:
        n_sal0 = int(round(i * 0.02))
        n_bulk = ((i - n_sal0) // 64) * 64
        n_sal = i - n_bulk
        bpw_sal = 8.0 + 16.0 / n_sal
        tot_bits += o * (n_sal * bpw_sal + n_bulk * 2.0625)
    calc_bpw = round(tot_bits / tot_p, 4)
    if abs(calc_bpw - sal_bpw) > 1e-4:
        errors.append(f"Salient-2% BPW mismatch: calculated {calc_bpw} vs archived {sal_bpw}")

    hybrid = (FORMATS_DIR / "hybrid-recipes.md").read_text(encoding="utf-8")
    if "2.3719" not in hybrid or "2.18125" not in hybrid:
        errors.append("hybrid-recipes.md: must document both nominal 2.18125 bpw and measured 2.3719 bpw layout")

    # 4. Verify sp-rig-2d.md does not repeat the inconsistent TTFT percentage range
    sprig_md = (FORMATS_DIR / "sp-rig-2d.md").read_text(encoding="utf-8")
    if re.search(r"-26%.*-41%", sprig_md):
        errors.append("sp-rig-2d.md: inconsistent -26% to -41% TTFT range must not be present")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify generated tables, arithmetic, and links")
    mode.add_argument("--update", action="store_true", help="Regenerate marked tables in formats/BENCHMARKS.md")
    args = ap.parse_args(argv)

    if args.update:
        txt = BENCHMARKS_MD.read_text(encoding="utf-8")
        for name, fn in GENERATED_SECTIONS.items():
            txt = replace_section(txt, name, fn())
        BENCHMARKS_MD.write_text(txt, encoding="utf-8")
        print(f"Updated generated tables in {BENCHMARKS_MD.relative_to(FORMATS_DIR.parent)}")
        return 0

    errors: list[str] = []
    errors.extend(check_json_files())
    errors.extend(check_markdown_links())

    current = BENCHMARKS_MD.read_text(encoding="utf-8")
    expected = current
    try:
        for name, fn in GENERATED_SECTIONS.items():
            expected = replace_section(expected, name, fn())
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if current != expected:
            errors.append(
                "BENCHMARKS.md: generated tables are out of sync with formats/data/*.json "
                "(run: python3 formats/check_benchmarks.py --update)"
            )

    errors.extend(check_study_and_prose())

    if errors:
        for err in errors:
            print(f"check-formats: {err}", file=sys.stderr)
        print(f"check-formats: FAILED ({len(errors)} problem(s))", file=sys.stderr)
        return 1

    print("check-formats: OK (all generated tables, archived metrics, and Markdown links verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
