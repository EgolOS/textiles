#!/usr/bin/env python3
"""Generate and verify tables, layouts, arm-level metrics, and links in formats/.

Usage:
  python3 formats/check_benchmarks.py           # verify tables, metrics, layouts, and links
  python3 formats/check_benchmarks.py --check   # same as default
  python3 formats/check_benchmarks.py --update  # regenerate marked tables in formats/BENCHMARKS.md
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

DEFAULT_FORMATS_DIR = Path(__file__).resolve().parent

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

QWEN3_06B_SHAPES: list[tuple[str, int, int]] = [
    ("q_proj", 2048, 1024),
    ("k_proj", 1024, 1024),
    ("v_proj", 1024, 1024),
    ("o_proj", 1024, 2048),
    ("gate_proj", 3072, 1024),
    ("up_proj", 3072, 1024),
    ("down_proj", 1024, 3072),
]


def load_json(data_dir: Path, name: str):
    return json.loads((data_dir / name).read_text(encoding="utf-8"))


def compute_salient_layer_layout(
    in_dim: int,
    salient_frac: float = 0.02,
    wht_block: int = 64,
    scale_group: int = 128,
    bulk_payload_bpw: float = 2.0,
) -> dict[str, float | int | bool]:
    """Independently compute simulated cross-row vs physical row-local BPW for salient split."""
    n_sal0 = int(round(in_dim * salient_frac))
    n_bulk = ((in_dim - n_sal0) // wht_block) * wht_block
    n_sal = in_dim - n_bulk
    sal_bits = n_sal * 8.0 + 16.0  # FP8 weights + 1 FP16 scale per row

    n_groups = math.ceil(n_bulk / scale_group)
    sim_bulk_bits = n_bulk * (bulk_payload_bpw + 8.0 / scale_group)
    row_scale_bulk_bits = bulk_payload_bpw * n_bulk + 8.0 * n_groups
    row_padded_bulk_bits = n_groups * (scale_group * bulk_payload_bpw + 8.0)

    return {
        "in_dim": in_dim,
        "n_sal": n_sal,
        "n_bulk": n_bulk,
        "n_groups": n_groups,
        "partial_group": (n_bulk % scale_group) != 0,
        "sim_cross_row_bpw": (sal_bits + sim_bulk_bits) / in_dim,
        "row_local_scale_bpw": (sal_bits + row_scale_bulk_bits) / in_dim,
        "row_local_padded_bpw": (sal_bits + row_padded_bulk_bits) / in_dim,
    }


def compute_salient_model_layout(
    shapes: list[tuple[str, int, int]] = QWEN3_06B_SHAPES,
    salient_frac: float = 0.02,
    wht_block: int = 64,
    scale_group: int = 128,
    bulk_payload_bpw: float = 2.0,
) -> dict[str, float]:
    tot_params = 0
    sim_bits = 0.0
    row_scale_bits = 0.0
    row_padded_bits = 0.0
    sal_params = 0
    for _, out_d, in_d in shapes:
        info = compute_salient_layer_layout(
            in_d,
            salient_frac=salient_frac,
            wht_block=wht_block,
            scale_group=scale_group,
            bulk_payload_bpw=bulk_payload_bpw,
        )
        params = out_d * in_d
        tot_params += params
        sal_params += out_d * int(info["n_sal"])
        sim_bits += params * float(info["sim_cross_row_bpw"])
        row_scale_bits += params * float(info["row_local_scale_bpw"])
        row_padded_bits += params * float(info["row_local_padded_bpw"])
    return {
        "salient_frac_effective": sal_params / tot_params,
        "sim_cross_row_bpw": sim_bits / tot_params,
        "row_local_scale_bpw": row_scale_bits / tot_params,
        "row_local_padded_bpw": row_padded_bits / tot_params,
    }


def render_qwen3_table(data_dir: Path) -> str:
    rows = load_json(data_dir, "qwen3_eval_results.json") + load_json(data_dir, "qwen3_gptq_results.json")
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


def render_gemv_table(data_dir: Path) -> str:
    v1 = load_json(data_dir, "loom_bench_results.json")
    v2 = load_json(data_dir, "loom_bench_v2_results.json")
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


def render_wmma16_table(data_dir: Path) -> str:
    v2 = load_json(data_dir, "loom_bench_v2_results.json")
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


def replace_section(text: str, name: str, body: str, doc_label: str) -> str:
    start_tag = f"<!-- BEGIN GENERATED: {name} -->"
    end_tag = f"<!-- END GENERATED: {name} -->"
    pattern = re.compile(re.escape(start_tag) + r".*?" + re.escape(end_tag), re.DOTALL)
    replacement = f"{start_tag}\n{body}\n{end_tag}"
    if not pattern.search(text):
        raise ValueError(f"missing markers {start_tag} .. {end_tag} in {doc_label}")
    return pattern.sub(replacement, text, count=1)


def extract_section(markdown: str, heading_prefix: str) -> str | None:
    lines = markdown.splitlines()
    start_idx = None
    level = 0
    for idx, line in enumerate(lines):
        if line.startswith(heading_prefix):
            start_idx = idx + 1
            level = len(line) - len(line.lstrip("#"))
            break
    if start_idx is None:
        return None
    out: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            cur_level = len(stripped) - len(stripped.lstrip("#"))
            if cur_level <= level and (len(stripped) == cur_level or stripped[cur_level] == " "):
                break
        out.append(line)
    return "\n".join(out)


def parse_first_markdown_table(section_text: str) -> tuple[list[str], list[dict[str, str]]]:
    lines = section_text.splitlines()
    table_lines: list[str] = []
    in_table = False
    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            table_lines.append(s)
            in_table = True
        elif in_table:
            break
    if len(table_lines) < 3:
        return [], []

    def split_row(row_line: str) -> list[str]:
        return [cell.strip() for cell in row_line.strip("|").split("|")]

    headers = split_row(table_lines[0])
    rows: list[dict[str, str]] = []
    for row_line in table_lines[2:]:
        cells = split_row(row_line)
        if len(cells) != len(headers):
            continue
        rows.append(dict(zip(headers, cells)))
    return headers, rows


def extract_backtick_id(cell: str) -> str | None:
    m = re.search(r"`([^`]+)`", cell)
    return m.group(1).strip() if m else None


def clean_cell(cell: str) -> str:
    return cell.replace("**", "").replace("*", "").replace("`", "").strip()


def check_float_cell(
    actual_str: str,
    expected: float,
    decimals: int,
    context: str,
    errors: list[str],
    allow_signed: bool = False,
) -> None:
    try:
        actual = float(actual_str)
    except ValueError:
        errors.append(f"{context}: could not parse float from {actual_str!r}")
        return
    # Allow exact rounding (both half-to-even and half-away-from-zero) at documented precision
    tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
    if abs(actual - expected) > tol:
        fmt = f"{expected:+.{decimals}f}" if allow_signed else f"{expected:.{decimals}f}"
        errors.append(f"{context}: got {actual_str!r}, expected {fmt!r} (archived {expected})")


def verify_arm_table(
    study: str,
    heading_prefix: str,
    section_label: str,
    arm_col: str,
    expected_arms: set[str],
    errors: list[str],
) -> dict[str, dict[str, str]]:
    section = extract_section(study, heading_prefix)
    if section is None:
        errors.append(f"DEEPSEEK_V41_STUDY.md: missing section {heading_prefix!r}")
        return {}
    headers, rows = parse_first_markdown_table(section)
    if not headers or arm_col not in headers:
        errors.append(f"DEEPSEEK_V41_STUDY.md ({section_label}): missing table or arm column {arm_col!r}")
        return {}
    by_arm: dict[str, dict[str, str]] = {}
    for row in rows:
        arm_id = extract_backtick_id(row[arm_col])
        if not arm_id:
            errors.append(f"DEEPSEEK_V41_STUDY.md ({section_label}): could not parse arm id from {row[arm_col]!r}")
            continue
        if arm_id in by_arm:
            errors.append(f"DEEPSEEK_V41_STUDY.md ({section_label}): duplicate arm row {arm_id!r}")
            continue
        by_arm[arm_id] = row
    missing = sorted(expected_arms - set(by_arm))
    extra = sorted(set(by_arm) - expected_arms)
    if missing:
        errors.append(f"DEEPSEEK_V41_STUDY.md ({section_label}): missing arm row(s): {', '.join(missing)}")
    if extra:
        errors.append(f"DEEPSEEK_V41_STUDY.md ({section_label}): unexpected arm row(s): {', '.join(extra)}")
    return by_arm


def verify_phase1_table(study: str, data_dir: Path, errors: list[str]) -> None:
    hl = load_json(data_dir, "ds41_halogen_live_results.json")["arms"]
    by_arm = verify_arm_table(
        study,
        "### 4.2 ",
        "Phase 1 table",
        "Arm",
        set(hl.keys()),
        errors,
    )
    for arm, row in by_arm.items():
        if arm not in hl:
            continue
        d0 = hl[arm]["d0"]
        d5 = hl[arm]["d5"]
        lg = hl[arm]["logits_vs_stock"]
        ctx = f"DEEPSEEK_V41_STUDY.md Phase 1[{arm}]"

        m_d0 = re.search(r"([0-9]+\.[0-9]+)\s+tok/s\s*\(([0-9]+\.[0-9]+)×\)", clean_cell(row["`d=0` Pure Decode (`vs Stock`)"]))
        if not m_d0:
            errors.append(f"{ctx}: could not parse d=0 decode cell {row['`d=0` Pure Decode (`vs Stock`)']!r}")
        else:
            check_float_cell(m_d0.group(1), d0["mean_decode_tok_s"], 2, f"{ctx} d=0 tok/s", errors)
            check_float_cell(m_d0.group(2), d0["speedup_vs_stock"], 3, f"{ctx} d=0 speedup", errors)

        m_lat = re.search(r"([0-9]+\.[0-9]+)\s*ms/t", clean_cell(row["`d=0` Latency"]))
        if not m_lat:
            errors.append(f"{ctx}: could not parse d=0 latency cell {row['`d=0` Latency']!r}")
        else:
            check_float_cell(m_lat.group(1), d0["mean_decode_ms_tok"], 2, f"{ctx} d=0 ms/t", errors)

        m_d5 = re.search(r"([0-9]+\.[0-9]+)\s+tok/s", clean_cell(row["`d=5` DSpark Decode"]))
        if not m_d5:
            errors.append(f"{ctx}: could not parse d=5 decode cell {row['`d=5` DSpark Decode']!r}")
        else:
            check_float_cell(m_d5.group(1), d5["mean_decode_tok_s"], 2, f"{ctx} d=5 tok/s", errors)

        m_pf = re.search(r"([0-9]+\.[0-9]+)\s*/\s*([0-9]+\.[0-9]+)\s+tok/s", clean_cell(row["Prefill 1K (`d=0` / `d=5`)"]))
        if not m_pf:
            errors.append(f"{ctx}: could not parse prefill cell {row['Prefill 1K (`d=0` / `d=5`)']!r}")
        else:
            check_float_cell(m_pf.group(1), d0["prefill_tok_s"], 1, f"{ctx} d=0 prefill", errors)
            check_float_cell(m_pf.group(2), d5["prefill_tok_s"], 1, f"{ctx} d=5 prefill", errors)

        if clean_cell(row["Quality Tasks"]) != d0["quality_score"]:
            errors.append(f"{ctx} quality: got {clean_cell(row['Quality Tasks'])!r}, expected {d0['quality_score']!r}")

        t1 = clean_cell(row["Top-1 Agree"]).rstrip("%")
        t5 = clean_cell(row["Top-5 Agree"]).rstrip("%")
        check_float_cell(t1, lg["top1_agree_pct"], 2, f"{ctx} Top-1", errors)
        check_float_cell(t5, lg["top5_agree_pct"], 2, f"{ctx} Top-5", errors)

        kl_parts = [p.strip() for p in clean_cell(row["Top-20 KL (med / mean / p95)"]).split("/")]
        if len(kl_parts) != 3:
            errors.append(f"{ctx}: could not parse KL cell {row['Top-20 KL (med / mean / p95)']!r}")
        else:
            check_float_cell(kl_parts[0], lg["kl_median"], 4, f"{ctx} KL med", errors)
            check_float_cell(kl_parts[1], lg["kl_mean"], 4, f"{ctx} KL mean", errors)
            check_float_cell(kl_parts[2], lg["kl_p95"], 4, f"{ctx} KL p95", errors)

        m_dppl = re.search(r"([+-]?[0-9]+\.[0-9]+)%\s*\((\d+)", clean_cell(row["Paired GT `ΔPPL` (`n`)"]))
        if not m_dppl:
            errors.append(f"{ctx}: could not parse Paired GT ΔPPL cell {row['Paired GT `ΔPPL` (`n`)']!r}")
        else:
            check_float_cell(m_dppl.group(1), lg["gt_delta_ppl_pct"], 2, f"{ctx} GT ΔPPL%", errors, allow_signed=True)
            if int(m_dppl.group(2)) != lg["gt_matched_steps"]:
                errors.append(f"{ctx} matched steps: got {m_dppl.group(2)}, expected {lg['gt_matched_steps']}")


def verify_phase2_table(study: str, data_dir: Path, errors: list[str]) -> None:
    p2 = load_json(data_dir, "ds41_phase2_summary.json")
    by_arm = verify_arm_table(
        study,
        "### 5.2 ",
        "Phase 2 table",
        "Arm",
        set(p2.keys()),
        errors,
    )
    for arm, row in by_arm.items():
        if arm not in p2:
            continue
        v = p2[arm]
        ctx = f"DEEPSEEK_V41_STUDY.md Phase 2[{arm}]"
        check_float_cell(clean_cell(row["`d=0` (tok/s)"]), v["d0_tok_s"], 2, f"{ctx} d=0 tok/s", errors)
        check_float_cell(clean_cell(row["`d=5` (tok/s)"]), v["d5_tok_s"], 2, f"{ctx} d=5 tok/s", errors)
        check_float_cell(clean_cell(row["Prefill 1K (tok/s)"]), v["prefill_tok_s"], 1, f"{ctx} prefill", errors)
        if clean_cell(row["Qual"]) != v["quality"]:
            errors.append(f"{ctx} quality: got {clean_cell(row['Qual'])!r}, expected {v['quality']!r}")
        check_float_cell(clean_cell(row["Top-1"]).rstrip("%"), v["top1_pct"], 2, f"{ctx} Top-1", errors)
        check_float_cell(clean_cell(row["Top-5"]).rstrip("%"), v["top5_pct"], 2, f"{ctx} Top-5", errors)
        kl_parts = [p.strip() for p in clean_cell(row["KL med / p95"]).split("/")]
        if len(kl_parts) != 2:
            errors.append(f"{ctx}: could not parse KL med / p95 cell {row['KL med / p95']!r}")
        else:
            check_float_cell(kl_parts[0], v["kl_med"], 4, f"{ctx} KL med", errors)
            check_float_cell(kl_parts[1], v["kl_p95"], 4, f"{ctx} KL p95", errors)
        check_float_cell(
            clean_cell(row["Paired `ΔPPL`"]).rstrip("%"),
            v["dppl_pct"],
            2,
            f"{ctx} Paired ΔPPL%",
            errors,
            allow_signed=True,
        )


def verify_phase3_table_and_narrative(study: str, data_dir: Path, errors: list[str]) -> None:
    p3 = load_json(data_dir, "ds41_phase3_0250_summary.json")
    stock = p3["stock_0250"]
    by_arm = verify_arm_table(
        study,
        "## 6. ",
        "Phase 3 table",
        "Arm (`halogen-flash-server:0.25.0`)",
        set(p3.keys()),
        errors,
    )
    for arm, row in by_arm.items():
        if arm not in p3:
            continue
        v = p3[arm]
        ctx = f"DEEPSEEK_V41_STUDY.md Phase 3[{arm}]"

        m_d0 = re.search(
            r"([0-9]+\.[0-9]+)\s*\((?:([+-][0-9]+\.[0-9]+)%,\s*)?([0-9]+\.[0-9]+)\s*ms/t\)",
            clean_cell(row["`d=0` (tok/s, ms/t)"]),
        )
        if not m_d0:
            errors.append(f"{ctx}: could not parse d=0 cell {row['`d=0` (tok/s, ms/t)']!r}")
        else:
            check_float_cell(m_d0.group(1), v["d0_tok_s"], 2, f"{ctx} d=0 tok/s", errors)
            if m_d0.group(2) is not None:
                exp_pct = (v["d0_tok_s"] / stock["d0_tok_s"] - 1.0) * 100.0
                check_float_cell(m_d0.group(2), exp_pct, 1, f"{ctx} d=0 delta%", errors, allow_signed=True)
            check_float_cell(m_d0.group(3), v["d0_ms_tok"], 2, f"{ctx} d=0 ms/t", errors)

        m_d5 = re.search(
            r"([0-9]+\.[0-9]+)\s*\((?:([+-][0-9]+\.[0-9]+)%,\s*)?([0-9]+\.[0-9]+)\s*ms/t\)",
            clean_cell(row["`d=5` (tok/s, ms/t)"]),
        )
        if not m_d5:
            errors.append(f"{ctx}: could not parse d=5 cell {row['`d=5` (tok/s, ms/t)']!r}")
        else:
            check_float_cell(m_d5.group(1), v["d5_tok_s"], 2, f"{ctx} d=5 tok/s", errors)
            if m_d5.group(2) is not None:
                exp_pct = (v["d5_tok_s"] / stock["d5_tok_s"] - 1.0) * 100.0
                check_float_cell(m_d5.group(2), exp_pct, 1, f"{ctx} d=5 delta%", errors, allow_signed=True)
            check_float_cell(m_d5.group(3), v["d5_ms_tok"], 2, f"{ctx} d=5 ms/t", errors)

        m_pf = re.search(r"([0-9]+\.[0-9]+)\s+tok/s", clean_cell(row["Prefill 1K (`d=0`)"]))
        if not m_pf:
            errors.append(f"{ctx}: could not parse prefill cell {row['Prefill 1K (`d=0`)']!r}")
        else:
            check_float_cell(m_pf.group(1), v["prefill_tok_s"], 1, f"{ctx} d=0 prefill", errors)

        if clean_cell(row["Qual"]) != v["quality"]:
            errors.append(f"{ctx} quality: got {clean_cell(row['Qual'])!r}, expected {v['quality']!r}")

        check_float_cell(clean_cell(row["Top-1"]).rstrip("%"), v["top1_pct"], 2, f"{ctx} Top-1", errors)
        check_float_cell(clean_cell(row["Top-5"]).rstrip("%"), v["top5_pct"], 2, f"{ctx} Top-5", errors)

        kl_parts = [p.strip() for p in clean_cell(row["KL med / mean / p95"]).split("/")]
        if len(kl_parts) != 3:
            errors.append(f"{ctx}: could not parse KL cell {row['KL med / mean / p95']!r}")
        else:
            check_float_cell(kl_parts[0], v["kl_med"], 4, f"{ctx} KL med", errors)
            check_float_cell(kl_parts[1], v["kl_mean"], 4, f"{ctx} KL mean", errors)
            check_float_cell(kl_parts[2], v["kl_p95"], 4, f"{ctx} KL p95", errors)

        m_ppl = re.search(r"([0-9]+\.[0-9]+)\s*→\s*([0-9]+\.[0-9]+)\s*\((\d+)\)", clean_cell(row["Stock → Arm PPL (`n`)"]))
        if not m_ppl:
            errors.append(f"{ctx}: could not parse Stock → Arm PPL cell {row['Stock → Arm PPL (`n`)']!r}")
        else:
            check_float_cell(m_ppl.group(1), v["stock_ppl"], 4, f"{ctx} stock_ppl", errors)
            check_float_cell(m_ppl.group(2), v["arm_ppl"], 4, f"{ctx} arm_ppl", errors)
            if int(m_ppl.group(3)) != v["common_gt_n"]:
                errors.append(f"{ctx} common_gt_n: got {m_ppl.group(3)}, expected {v['common_gt_n']}")

        check_float_cell(
            clean_cell(row["Paired `ΔPPL`"]).rstrip("%"),
            v["dppl_pct"],
            2,
            f"{ctx} Paired ΔPPL%",
            errors,
            allow_signed=True,
        )

    # Validate arm-attributed narrative sentences in Key Phase 3 Findings
    findings = extract_section(study, "### Key Phase 3 Findings")
    if findings is None:
        errors.append("DEEPSEEK_V41_STUDY.md: missing '### Key Phase 3 Findings' section")
        return

    # Bullet 1: full40_sprig_mix vs stock_0250 throughput & latency narrative
    b1_match = re.search(r"1\.\s+\*\*Measured System & Throughput Results.*?(?=\n2\.\s+\*\*|\Z)", findings, re.DOTALL)
    if not b1_match:
        errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative: missing Bullet 1 (Measured System & Throughput Results)")
    else:
        b1 = b1_match.group(0)
        full40 = p3["full40_sprig_mix"]
        if "`full40_sprig_mix`" not in b1:
            errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative[Bullet 1]: missing `full40_sprig_mix` subject label")

        m_b1_d0 = re.search(
            r"\*\*`([0-9]+\.[0-9]+)\s+tok/s`\s*\(`([0-9]+\.[0-9]+)\s+ms/tok`\)\s*`d=0`\s+decode\*\*\s*"
            r"\(`([+-][0-9]+\.[0-9]+)%`\s+faster than `stock_0250`\s+`([0-9]+\.[0-9]+)\s+tok/s`\s*/\s*`([0-9]+\.[0-9]+)\s+ms/tok`\)",
            b1,
        )
        if not m_b1_d0:
            errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative[full40_sprig_mix vs stock_0250]: missing or malformed d=0 decode comparison")
        else:
            exp_d0_pct = (full40["d0_tok_s"] / stock["d0_tok_s"] - 1.0) * 100.0
            check_float_cell(m_b1_d0.group(1), full40["d0_tok_s"], 2, "Phase 3 narrative[full40_sprig_mix] d=0 tok/s", errors)
            check_float_cell(m_b1_d0.group(2), full40["d0_ms_tok"], 2, "Phase 3 narrative[full40_sprig_mix] d=0 ms/tok", errors)
            check_float_cell(m_b1_d0.group(3), exp_d0_pct, 1, "Phase 3 narrative[full40_sprig_mix vs stock_0250] d=0 delta%", errors, allow_signed=True)
            check_float_cell(m_b1_d0.group(4), stock["d0_tok_s"], 2, "Phase 3 narrative[stock_0250] d=0 tok/s", errors)
            check_float_cell(m_b1_d0.group(5), stock["d0_ms_tok"], 2, "Phase 3 narrative[stock_0250] d=0 ms/tok", errors)

        m_b1_d5 = re.search(
            r"`d=5`\s+speculative decode measured\s+\*\*`([0-9]+\.[0-9]+)\s+tok/s`\*\*\s*"
            r"\(`([+-][0-9]+\.[0-9]+)%`\s+vs `stock_0250`\s+`([0-9]+\.[0-9]+)\s+tok/s`",
            b1,
        )
        if not m_b1_d5:
            errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative[full40_sprig_mix vs stock_0250]: missing or malformed d=5 decode comparison")
        else:
            exp_d5_pct = (full40["d5_tok_s"] / stock["d5_tok_s"] - 1.0) * 100.0
            check_float_cell(m_b1_d5.group(1), full40["d5_tok_s"], 2, "Phase 3 narrative[full40_sprig_mix] d=5 tok/s", errors)
            check_float_cell(m_b1_d5.group(2), exp_d5_pct, 1, "Phase 3 narrative[full40_sprig_mix vs stock_0250] d=5 delta%", errors, allow_signed=True)
            check_float_cell(m_b1_d5.group(3), stock["d5_tok_s"], 2, "Phase 3 narrative[stock_0250] d=5 tok/s", errors)

        m_b1_pf = re.search(
            r"`d=0`\s+1K prefill measured\s+\*\*`([0-9]+\.[0-9]+)\s+tok/s`\*\*\s*\(`vs\s+([0-9]+\.[0-9]+)\s+tok/s`\s+stock\)",
            b1,
        )
        if not m_b1_pf:
            errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative[full40_sprig_mix vs stock_0250]: missing or malformed d=0 1K prefill comparison")
        else:
            check_float_cell(m_b1_pf.group(1), full40["prefill_tok_s"], 1, "Phase 3 narrative[full40_sprig_mix] d=0 prefill", errors)
            check_float_cell(m_b1_pf.group(2), stock["prefill_tok_s"], 1, "Phase 3 narrative[stock_0250] d=0 prefill", errors)

    # Bullet 2: arm-attributed KL, ΔPPL, PPL pair, sample count, and l0_13_sprig150 quality / d=5 perf
    for arm in ("l0_13_sprig150", "full40_sprig_mix"):
        v = p3[arm]
        pat = re.compile(
            rf"`{re.escape(arm)}`[^\n]*?"
            r"KL med\s*=\s*([0-9]+\.[0-9]+)`\s*/\s*`KL mean\s*=\s*([0-9]+\.[0-9]+)`\s*/\s*"
            r"\*\*`([+-]?[0-9]+\.[0-9]+)%` paired `ΔPPL`\*\*\s*"
            r"\(`([0-9]+\.[0-9]+)\s*→\s*([0-9]+\.[0-9]+)`,\s*`n\s*=\s*(\d+)`"
        )
        m = pat.search(findings)
        if not m:
            errors.append(
                f"DEEPSEEK_V41_STUDY.md Phase 3 narrative[{arm}]: missing or malformed arm-attributed KL/PPL summary"
            )
            continue
        ctx = f"DEEPSEEK_V41_STUDY.md Phase 3 narrative[{arm}]"
        check_float_cell(m.group(1), v["kl_med"], 4, f"{ctx} KL med", errors)
        check_float_cell(m.group(2), v["kl_mean"], 4, f"{ctx} KL mean", errors)
        check_float_cell(m.group(3), v["dppl_pct"], 2, f"{ctx} ΔPPL%", errors, allow_signed=True)
        check_float_cell(m.group(4), v["stock_ppl"], 4, f"{ctx} stock_ppl", errors)
        check_float_cell(m.group(5), v["arm_ppl"], 4, f"{ctx} arm_ppl", errors)
        if int(m.group(6)) != v["common_gt_n"]:
            errors.append(f"{ctx} common_gt_n: got {m.group(6)}, expected {v['common_gt_n']}")

    l0 = p3["l0_13_sprig150"]
    m_l0_perf = re.search(
        r"`l0_13_sprig150`[^\n]*?passing `([^`]+)` quality tasks and beating stock `d=5` at `([0-9]+\.[0-9]+)\s+tok/s`",
        findings,
    )
    if not m_l0_perf:
        errors.append("DEEPSEEK_V41_STUDY.md Phase 3 narrative[l0_13_sprig150]: missing or malformed quality / d=5 tok/s summary")
    else:
        if m_l0_perf.group(1) != l0["quality"]:
            errors.append(
                f"DEEPSEEK_V41_STUDY.md Phase 3 narrative[l0_13_sprig150] quality: got {m_l0_perf.group(1)!r}, expected {l0['quality']!r}"
            )
        check_float_cell(m_l0_perf.group(2), l0["d5_tok_s"], 2, "Phase 3 narrative[l0_13_sprig150] d=5 tok/s", errors)


def verify_weight_audit_tables(study: str, data_dir: Path, errors: list[str]) -> None:
    wa = load_json(data_dir, "ds41_weight_audit.json")

    dense_sec = extract_section(study, "### 2.1 ")
    if dense_sec is None:
        errors.append("DEEPSEEK_V41_STUDY.md: missing section '### 2.1 '")
    else:
        _, rows = parse_first_markdown_table(dense_sec)
        key_map = {
            "Q4_K": "Sweetspot Q4_K (4.50b)",
            "WHT + E8-Warp-4": "WHT+E8-Warp-4 (4.125b)",
            "Raw E8-Warp-4": "Raw E8-Warp-4 (4.125b)",
            "WHT + 1MAD-Warp 3b": "WHT+1MAD-Warp 3b (3.06b)",
            "WHT + E8-Warp-3": "WHT+E8-Warp-3 (3.125b)",
            "Raw E8-Warp-3": "Raw E8-Warp-3 (3.125b)",
            "WHT + SP-Poly5 2.5b": "WHT+SP-Poly5 2.5b (2.56b)",
        }
        seen_dense: set[str] = set()
        for row in rows:
            fid = extract_backtick_id(row["Format"])
            if fid not in key_map:
                errors.append(f"DEEPSEEK_V41_STUDY.md Section 2.1: unexpected format row {row['Format']!r}")
                continue
            jkey = key_map[fid]
            seen_dense.add(jkey)
            vals = wa["dense_summary"][jkey]
            worst = wa["dense_detail"]["L39.ffn.shared_experts.w2"][jkey]
            ctx = f"DEEPSEEK_V41_STUDY.md Section 2.1[{fid}]"
            check_float_cell(clean_cell(row["Eff. BPW"]), vals["bpw"], 3, f"{ctx} BPW", errors)
            check_float_cell(clean_cell(row["Mean SNR (dB)"]).replace(" dB", ""), vals["mean_snr_db"], 3, f"{ctx} SNR", errors)
            m_w = re.search(r"([0-9]+\.[0-9]+)\s*dB", clean_cell(row["Worst Outlier (`L39.sh.w2`)"]))
            if not m_w:
                errors.append(f"{ctx}: could not parse worst outlier cell")
            else:
                check_float_cell(m_w.group(1), worst, 3, f"{ctx} worst SNR", errors)
            check_float_cell(clean_cell(row["Mean Cosine"]), vals["mean_cos"], 5, f"{ctx} cosine", errors)
        missing_d = sorted(set(wa["dense_summary"]) - seen_dense)
        if missing_d:
            errors.append(f"DEEPSEEK_V41_STUDY.md Section 2.1: missing format row(s): {', '.join(missing_d)}")

    moe_sec = extract_section(study, "### 2.2 ")
    if moe_sec is None:
        errors.append("DEEPSEEK_V41_STUDY.md: missing section '### 2.2 '")
    else:
        _, rows = parse_first_markdown_table(moe_sec)
        moe_map = {
            "VQ13-INT8": ("early_vq13", "Sweetspot Stock (VQ13/VQ12)"),
            "VQ12": ("late_vq12", "Sweetspot Stock (VQ13/VQ12)"),
            "WHT + SP-Poly5 2.0b": ("late_vq12", "WHT+SP-Poly5 2.0b (g256)"),
            "WHT + SP-Poly5 1.5b": None,
            "WHT + SP-Poly5 1.25b": None,
        }
        seen_moe: set[tuple[str, str]] = set()
        for row in rows:
            fmt_raw = row["Format"]
            fid = extract_backtick_id(fmt_raw)
            if fid in ("VQ13-INT8", "VQ12"):
                bucket, jkey = moe_map[fid]
            elif fid == "WHT + SP-Poly5 2.0b":
                bucket, jkey = "late_vq12", "WHT+SP-Poly5 2.0b (g256)"
            elif fid == "WHT + SP-Poly5 1.5b":
                bucket = "late_vq12"
                jkey = "WHT+SP-Poly5 1.5b (g256)" if "(g256)" in fmt_raw else "WHT+SP-Poly5 1.5b (row)"
            elif fid == "WHT + SP-Poly5 1.25b":
                bucket = "late_vq12"
                jkey = "WHT+SP-Poly5 1.25b (g256)" if "(g256)" in fmt_raw else "WHT+SP-Poly5 1.25b (row)"
            else:
                errors.append(f"DEEPSEEK_V41_STUDY.md Section 2.2: unexpected MoE row {fmt_raw!r}")
                continue
            seen_moe.add((bucket, jkey))
            vals = wa["moe_summary"][bucket][jkey]
            ctx = f"DEEPSEEK_V41_STUDY.md Section 2.2[{fid}:{jkey}]"
            check_float_cell(clean_cell(row["Eff. BPW"]), vals["bpw"], 3, f"{ctx} BPW", errors)
            m_snr = re.search(r"([0-9]+\.[0-9]+)\s*dB", clean_cell(row["Mean SNR (dB)"]))
            if not m_snr:
                errors.append(f"{ctx}: could not parse SNR cell")
            else:
                check_float_cell(m_snr.group(1), vals["mean_snr_db"], 3, f"{ctx} SNR", errors)
            check_float_cell(clean_cell(row["Mean Cosine"]), vals["mean_cos"], 5, f"{ctx} cosine", errors)
        expected_moe = {
            ("early_vq13", "Sweetspot Stock (VQ13/VQ12)"),
            ("late_vq12", "Sweetspot Stock (VQ13/VQ12)"),
            ("late_vq12", "WHT+SP-Poly5 2.0b (g256)"),
            ("late_vq12", "WHT+SP-Poly5 1.5b (g256)"),
            ("late_vq12", "WHT+SP-Poly5 1.5b (row)"),
            ("late_vq12", "WHT+SP-Poly5 1.25b (g256)"),
            ("late_vq12", "WHT+SP-Poly5 1.25b (row)"),
        }
        missing_m = sorted(expected_moe - seen_moe)
        if missing_m:
            errors.append(f"DEEPSEEK_V41_STUDY.md Section 2.2: missing MoE row(s): {missing_m}")


def check_markdown_links(formats_dir: Path) -> list[str]:
    errors: list[str] = []
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    for md in sorted(formats_dir.glob("*.md")):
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


def check_json_files(data_dir: Path) -> list[str]:
    errors: list[str] = []
    for jf in sorted(data_dir.glob("*.json")):
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"data/{jf.name}: invalid JSON: {exc}")
    return errors


def check_salient_split_documentation(formats_dir: Path, data_dir: Path, errors: list[str]) -> None:
    ev = {r["name"]: r for r in load_json(data_dir, "qwen3_eval_results.json")}
    sal_bpw_archived = ev["NOVEL Sal2%+Smooth+WHT SP-RIG 2.0b"]["bpw"]
    model_layout = compute_salient_model_layout(QWEN3_06B_SHAPES)

    if abs(round(model_layout["sim_cross_row_bpw"], 4) - sal_bpw_archived) > 1e-4:
        errors.append(
            f"Salient-2% simulated BPW mismatch: calculated {model_layout['sim_cross_row_bpw']:.6f} vs archived {sal_bpw_archived}"
        )

    # Independently verify partial-group row-local storage and 128-aligned case
    if abs(model_layout["row_local_scale_bpw"] - 2.375) > 1e-9:
        errors.append(
            f"Salient-2% row-local scale BPW mismatch: calculated {model_layout['row_local_scale_bpw']:.6f}"
        )
    if abs(model_layout["row_local_padded_bpw"] - 2.475) > 1e-9:
        errors.append(
            f"Salient-2% row-local 128-padded BPW mismatch: calculated {model_layout['row_local_padded_bpw']:.6f}"
        )
    aligned_5120 = compute_salient_layer_layout(5120)
    if aligned_5120["partial_group"] or abs(float(aligned_5120["row_local_scale_bpw"]) - 2.2140625) > 1e-9:
        errors.append(f"Salient-2% aligned in_dim=5120 layout mismatch: {aligned_5120}")

    hybrid = (formats_dir / "hybrid-recipes.md").read_text(encoding="utf-8")
    for required_token, desc in [
        ("2.18125", "nominal unaligned 2%/98% BPW"),
        ("2.3719", "archived simulated BPW"),
        ("2.371875", "exact simulated BPW"),
        ("2.375000", "row-local complete scale-byte BPW"),
        ("2.475000", "row-local 128-padded tile BPW"),
        ("2.2140625", "128-aligned in_dim=5120 BPW"),
        ("ceil(n_bulk / 128)", "row-local complete scale-byte formula"),
    ]:
        if required_token not in hybrid:
            errors.append(f"hybrid-recipes.md: missing {desc} ({required_token!r})")


def check_study_and_prose(formats_dir: Path, data_dir: Path) -> list[str]:
    errors: list[str] = []
    study = (formats_dir / "DEEPSEEK_V41_STUDY.md").read_text(encoding="utf-8")

    verify_weight_audit_tables(study, data_dir, errors)
    verify_phase1_table(study, data_dir, errors)
    verify_phase2_table(study, data_dir, errors)
    verify_phase3_table_and_narrative(study, data_dir, errors)

    for bad_pat, msg in [
        (r"cuts\s+`?ΔPPL`?\s+by\s+`?~3×`?", "E8-Warp-4 GPTQ reduction is 1.81x (8.00% -> 4.41%), not ~3x"),
        (r"-26%.*-41%", "unpaired/inconsistent -26% to -41% TTFT range must not be present"),
        (r"remaining\s+`\+22\.7%`", "must not attribute +22.7% by subtracting percentages over different stock baselines"),
    ]:
        if re.search(bad_pat, study):
            errors.append(f"DEEPSEEK_V41_STUDY.md: {msg}")

    check_salient_split_documentation(formats_dir, data_dir, errors)

    sprig_md = (formats_dir / "sp-rig-2d.md").read_text(encoding="utf-8")
    if re.search(r"-26%.*-41%", sprig_md):
        errors.append("sp-rig-2d.md: inconsistent -26% to -41% TTFT range must not be present")

    # Also validate cross-document Phase 3 performance narrative in sp-rig-2d.md and README.md
    p3 = load_json(data_dir, "ds41_phase3_0250_summary.json")
    stock_p3 = p3["stock_0250"]
    full40_p3 = p3["full40_sprig_mix"]
    m_sp3 = re.search(
        r"achieving\s+\*\*`([0-9]+\.[0-9]+)\s+tok/s`\s+`d=0`\*\*\s*"
        r"\(`([+-][0-9]+\.[0-9]+)%`\s+vs\s+`stock_0250`\s+`([0-9]+\.[0-9]+)\s+tok/s`\),\s*"
        r"`([0-9]+\.[0-9]+)\s+tok/s`\s+`d=5`,\s+and\s+`([0-9]+\.[0-9]+)\s+tok/s`\s+`d=0`\s+1K prefill",
        sprig_md,
    )
    if not m_sp3:
        errors.append("sp-rig-2d.md: missing or malformed Phase 3 performance summary")
    else:
        exp_pct = (full40_p3["d0_tok_s"] / stock_p3["d0_tok_s"] - 1.0) * 100.0
        check_float_cell(m_sp3.group(1), full40_p3["d0_tok_s"], 2, "sp-rig-2d.md[full40_sprig_mix] d=0 tok/s", errors)
        check_float_cell(m_sp3.group(2), exp_pct, 1, "sp-rig-2d.md[full40_sprig_mix vs stock_0250] d=0 delta%", errors, allow_signed=True)
        check_float_cell(m_sp3.group(3), stock_p3["d0_tok_s"], 2, "sp-rig-2d.md[stock_0250] d=0 tok/s", errors)
        check_float_cell(m_sp3.group(4), full40_p3["d5_tok_s"], 2, "sp-rig-2d.md[full40_sprig_mix] d=5 tok/s", errors)
        check_float_cell(m_sp3.group(5), full40_p3["prefill_tok_s"], 1, "sp-rig-2d.md[full40_sprig_mix] d=0 prefill", errors)

    readme_md = (formats_dir / "README.md").read_text(encoding="utf-8")
    m_rm3 = re.search(
        r"halogen-flash-server:0\.25\.0`\s*\(`~99\.1 GB`,\s*`([0-9]+\.[0-9]+)\s+tok/s`\s+`d=0`,\s*`([0-9]+\.[0-9]+)\s+tok/s`\s+`d=0`\s+1K prefill\)",
        readme_md,
    )
    if not m_rm3:
        errors.append("README.md: missing or malformed Phase 3 performance summary")
    else:
        check_float_cell(m_rm3.group(1), full40_p3["d0_tok_s"], 2, "README.md[full40_sprig_mix] d=0 tok/s", errors)
        check_float_cell(m_rm3.group(2), full40_p3["prefill_tok_s"], 1, "README.md[full40_sprig_mix] d=0 prefill", errors)

    return errors


CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}\s|={7}$|>{7}\s)")


def check_conflict_markers(formats_dir: Path) -> list[str]:
    errors: list[str] = []
    for path in sorted(formats_dir.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".json", ".py"}:
            continue
        if path.name == Path(__file__).name or path.name == "test_check_benchmarks.py":
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if CONFLICT_MARKER_RE.match(line):
                rel = path.relative_to(formats_dir)
                errors.append(f"{rel}:{lineno}: leftover git conflict marker")
    return errors


def check_all(formats_dir: Path) -> list[str]:
    data_dir = formats_dir / "data"
    benchmarks_md = formats_dir / "BENCHMARKS.md"
    errors: list[str] = []
    errors.extend(check_conflict_markers(formats_dir))
    errors.extend(check_json_files(data_dir))
    errors.extend(check_markdown_links(formats_dir))

    current = benchmarks_md.read_text(encoding="utf-8")
    expected = current
    try:
        for name, fn in GENERATED_SECTIONS.items():
            expected = replace_section(expected, name, fn(data_dir), str(benchmarks_md))
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if current != expected:
            errors.append(
                "BENCHMARKS.md: generated tables are out of sync with formats/data/*.json "
                "(run: python3 formats/check_benchmarks.py --update)"
            )

    errors.extend(check_study_and_prose(formats_dir, data_dir))
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify generated tables, arm metrics, layouts, and links")
    mode.add_argument("--update", action="store_true", help="Regenerate marked tables in formats/BENCHMARKS.md")
    ap.add_argument("--formats-dir", type=Path, default=DEFAULT_FORMATS_DIR, help="Path to formats/ directory")
    args = ap.parse_args(argv)

    formats_dir = args.formats_dir.resolve()
    data_dir = formats_dir / "data"
    benchmarks_md = formats_dir / "BENCHMARKS.md"

    if args.update:
        txt = benchmarks_md.read_text(encoding="utf-8")
        for name, fn in GENERATED_SECTIONS.items():
            txt = replace_section(txt, name, fn(data_dir), str(benchmarks_md))
        benchmarks_md.write_text(txt, encoding="utf-8")
        print(f"Updated generated tables in {benchmarks_md}")
        return 0

    errors = check_all(formats_dir)
    if errors:
        for err in errors:
            print(f"check-formats: {err}", file=sys.stderr)
        print(f"check-formats: FAILED ({len(errors)} problem(s))", file=sys.stderr)
        return 1

    print("check-formats: OK (all generated tables, arm-scoped metrics, layouts, and Markdown links verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
