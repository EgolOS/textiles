#!/usr/bin/env python3
"""Standalone verification & AMDGPU numerical parity test for W1 cold/hot-WMMA split.

Checks:
  1. Static graph, wiring, LDS, and clean-room invariants on
     programs/Quat3rnion/nemochonk/program/llm.loom (always run; no GPU required).
  2. AMDGPU (`gfx1151`) numerical parity via `loom-test --device=amdgpu` comparing:
       - @v16_moe_w1_cold + @v16_moe_w1_hot_wmma vs baseline @v16_moe_w1
       - @v32_moe_w1_cold + @v32_moe_w1_hot_wmma vs baseline @v32_moe_w1
     across:
       - cold-only batches (cnt = 1, 2, 3) -> exact 0-ULP parity
       - hot 1-tile batches (cnt = 4, 8, 16) -> BF16 WMMA parity + error bound
       - hot 2-tile batches (cnt = 17, 24, 32 on v32) -> exercises choose32 2-tile WMMA
       - mixed cold + hot batches with dead tokens and all three 2-bit scale paths
         (packed 2-bit delta, per-row overflow table, and raw-scale expert flag)

Usage:
  python3 tools/test-w1-hot-wmma.py --static-only
  python3 tools/test-w1-hot-wmma.py --device amdgpu
  LOOM_BIN=/path/to/loom/bin python3 tools/test-w1-hot-wmma.py --device amdgpu
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np


LLM_PATH = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"

N_W1 = 805306368 // 4       # 512 x 32 x 24 x 128 x 16 i8
N_S1 = 50333696 // 4        # 512 x 24576 i32 + 512 i32 flags
N_IN_16 = 16 * 768
N_IN_32 = 32 * 768
N_OUT_16 = 16 * 10 * 4096 // 2  # bf16 packed as i32
N_OUT_32 = 32 * 10 * 4096 // 2
N_PLAN_ALL_16 = 160 * 18
N_PLAN_COLD_16 = 160 * 8
N_PLAN_HOT_16 = 40 * 18
N_PLAN_ALL_32 = 320 * 34
N_PLAN_COLD_32 = 320 * 8
N_PLAN_HOT_32 = 80 * 34


def _extract_func(src: str, symbol: str) -> str:
    m = re.search(rf"^(?:low\.)?func\.def\b[^\n]*@{re.escape(symbol)}\(", src, re.M)
    if not m:
        raise ValueError(f"Missing func @{symbol}")
    start = m.start()
    end = src.index("\n}", start) + 2
    return src[start:end]


def _extract_kernel(src: str, symbol: str) -> str:
    m = re.search(rf'^kernel\.def\b[^\n]*export\("{re.escape(symbol)}"\)', src, re.M)
    if not m:
        raise ValueError(f"Missing kernel @{symbol}")
    start = m.start()
    lp = src.index("} launch(", start)
    end = src.index("\n}", lp) + 2
    return src[start:end]


def _specialize_indirect(k: str, gx: int, gy: int, nt: int) -> str:
    """Replace indirect (%lc_cnt: buffer) launch header with fixed grid for loom-test."""
    m = re.match(r"^(kernel\.def[^\n]*)\(%lc_cnt: buffer\) \{.*?\n\} launch\(", k, re.S)
    assert m, "Expected indirect (%lc_cnt: buffer) kernel"
    new_hdr = (
        f"{m.group(1)}() {{\n"
        f"  %nx = index.constant {gx} : index\n"
        f"  %ny = index.constant {gy} : index\n"
        f"  %nz = index.constant 1 : index\n"
        f"  %nt = index.constant {nt} : index\n"
        f"  kernel.launch.config workgroups(%nx, %ny, %nz) workgroup_size(%nt, %nz, %nz) : index\n"
        f"}} launch("
    )
    return new_hdr + k[m.end() :]


def _sum_workgroup_lds(k: str, sym: str) -> int:
    """Sum all buffer.alloca<workgroup> byte sizes declared in a kernel."""
    consts = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"(%\w+)\s*=\s*index\.constant\s+(\d+)\s*:\s*offset", k)
    }
    allocs = re.findall(r"buffer\.alloca<workgroup>\s+align\(\d+\)\s+(%\w+)\s*:\s*buffer", k)
    assert allocs, f"{sym} missing expected buffer.alloca<workgroup>"
    total = 0
    for var in allocs:
        assert var in consts, f"{sym} workgroup alloca size {var} is not a constant offset"
        total += consts[var]
    return total


def check_graph(src: str) -> None:
    """Verify static wiring, indirect launch configs, LDS bounds, and clean-room invariants."""
    lds_budgets = {"v16_moe_w1_hot_wmma": 2112, "v32_moe_w1_hot_wmma": 4224}
    lds_reported = {}
    for sym in ("v16_moe_w1_cold", "v16_moe_w1_hot_wmma", "v32_moe_w1_cold", "v32_moe_w1_hot_wmma"):
        k = _extract_kernel(src, sym)
        assert "kernel.assert" not in k, f"{sym} contains forbidden kernel.assert"
        assert "hs_" not in k and "nullsprung" not in k.lower(), f"{sym} contains forbidden symbol"
        assert f'export("{sym}") @{sym}(%lc_cnt: buffer)' in k, f"{sym} missing indirect %lc_cnt"
        if "hot_wmma" in sym:
            assert "vector.mma " in k, f"{sym} missing vector.mma"
            assert "func.call @pp_moe_decode32(" in k, f"{sym} should reuse @pp_moe_decode32"
            total_lds = _sum_workgroup_lds(k, sym)
            budget = lds_budgets[sym]
            assert total_lds <= budget, f"{sym} total workgroup LDS {total_lds} B exceeds {budget} B"
            lds_reported[sym] = total_lds
        else:
            assert "%is_four" not in k, f"{sym} should be trimmed to cnt=1..3 only"

    assert len(re.findall(r"kernel\.launch @v16_moe_w1_cold\[", src)) == 30
    assert len(re.findall(r"kernel\.launch @v16_moe_w1_hot_wmma\[", src)) == 30
    assert len(re.findall(r"kernel\.launch @v16_moe_w1\[", src)) == 0
    assert len(re.findall(r"kernel\.launch @v32_moe_w1_cold\[", src)) == 28
    assert len(re.findall(r"kernel\.launch @v32_moe_w1_hot_wmma\[", src)) == 28
    assert len(re.findall(r"kernel\.launch @v32_moe_w1\[", src)) == 0
    print(
        "STATIC CHECK PASS: 30 v16 + 28 v32 W1 cold/hot-WMMA sites wired cleanly "
        f"(total workgroup LDS: v16={lds_reported['v16_moe_w1_hot_wmma']} B, "
        f"v32={lds_reported['v32_moe_w1_hot_wmma']} B)"
    )


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view("<f4")


def _bf16_i32_to_f32(raw_i32: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(raw_i32, dtype="<i4").view("<u2")
    return (u16.astype("<u4") << 16).view("<f4")


def _synth_weights_and_scales(rng: np.random.Generator, active_experts: list[int], raw_expert: int, ov_expert: int):
    """Build synthetic MXFP4 W1 weights & 2-bit packed/overflow/raw scales for active experts."""
    w1_u8 = np.zeros(805306368, dtype=np.uint8)
    w1_view = w1_u8.view("<u1").reshape(512, 32, 24, 128, 16)
    s1_i32 = np.zeros(N_S1, dtype="<i4")
    s1_pk = s1_i32[: 512 * 24576].reshape(512, 12288, 2)
    s1_raw = s1_i32[: 512 * 24576].reshape(512, 24576)
    s1_flg = s1_i32[512 * 24576 :]

    for e in active_experts:
        w1_view[e] = rng.integers(0, 256, size=(32, 24, 128, 16), dtype=np.uint8)
        if e == raw_expert:
            # Raw-scale fallback path (s_flg[e] = 1): layout [tile=32, g=6, row_t=128] packed 4x u8 e8m0
            s1_flg[e] = 1
            raw_e8m0 = rng.integers(120, 127, size=(32, 6, 128, 4), dtype=np.uint8)
            s1_raw[e] = raw_e8m0.reshape(-1).view("<i4")
        else:
            # Packed 2-bit deltas: lo = base | (g0<<8) | (g1<<16) | (g2<<24), hi = g3 | (g4<<8) | (g5<<16) | (0<<24)
            base = rng.integers(121, 126, size=(4096,), dtype=np.uint32)
            d = rng.integers(0, 4, size=(4096, 6, 4), dtype=np.uint32)
            gbyte = d[:, :, 0] | (d[:, :, 1] << 2) | (d[:, :, 2] << 4) | (d[:, :, 3] << 6)
            lo = base | (gbyte[:, 0] << 8) | (gbyte[:, 1] << 16) | (gbyte[:, 2] << 24)
            hi = gbyte[:, 3] | (gbyte[:, 4] << 8) | (gbyte[:, 5] << 16)
            if e == ov_expert:
                # Exercise overflow table on rows 0..255 (tag=1 in hi[31:24], slot=row in lo[23:0])
                ov_rows = np.arange(256, dtype=np.uint32)
                lo[:256] = ov_rows
                hi[:256] = np.uint32(1 << 24)
                ov_e8m0 = rng.integers(119, 127, size=(256, 6, 4), dtype=np.uint8)
                s1_raw[e, 8192 : 8192 + 256 * 6] = ov_e8m0.reshape(-1).view("<i4")
            s1_pk[e, :4096, 0] = lo.view("<i4")
            s1_pk[e, :4096, 1] = hi.view("<i4")
    return w1_u8.view("<i4"), s1_i32


def _make_plans(batch: int, assignments: list[tuple[int, list[tuple[int, int]]]]):
    """Build plan_all, plan_cold, plan_hot matching route_dedup's exact layout."""
    n_all_rows = 160 if batch == 16 else 320
    n_all_cols = 18 if batch == 16 else 34
    n_hot_rows = 40 if batch == 16 else 80
    plan_all = np.full((n_all_rows, n_all_cols), -1, dtype="<i4")
    plan_all[:, 1] = 0
    plan_cold = np.full((n_all_rows, 8), -1, dtype="<i4")
    plan_cold[:, 1] = 0
    plan_hot = np.full((n_hot_rows, n_all_cols), -1, dtype="<i4")
    plan_hot[:, 1] = 0

    u_all = u_cold = u_hot = 0
    for expert, pairs in assignments:
        cnt = len(pairs)
        assert 1 <= cnt <= batch
        pks = [(tok << 4) | slot for tok, slot in pairs]
        plan_all[u_all, 0] = expert
        plan_all[u_all, 1] = cnt
        plan_all[u_all, 2 : 2 + cnt] = pks
        u_all += 1
        if cnt >= 4:
            plan_hot[u_hot, 0] = expert
            plan_hot[u_hot, 1] = cnt
            plan_hot[u_hot, 2 : 2 + cnt] = pks
            u_hot += 1
        else:
            plan_cold[u_cold, 0] = expert
            plan_cold[u_cold, 1] = cnt
            plan_cold[u_cold, 2 : 2 + cnt] = pks
            u_cold += 1
    return plan_all, plan_cold, plan_hot, u_all, u_cold, u_hot


def run_gpu_parity(src: str, device: str) -> None:
    loom_bin = os.environ.get("LOOM_BIN")
    loom_test = str(Path(loom_bin) / "loom-test") if loom_bin else shutil.which("loom-test")
    assert loom_test, "loom-test not found (set LOOM_BIN)"

    rng = np.random.default_rng(20261226)
    active_experts = [3, 17, 42, 105, 211, 333, 409, 511]
    raw_expert = 409
    ov_expert = 211

    with tempfile.TemporaryDirectory(prefix="test_w1_hot_wmma_") as td:
        tmp = Path(td)
        w1, s1 = _synth_weights_and_scales(rng, active_experts, raw_expert, ov_expert)
        np.save(tmp / "w1.npy", w1)
        np.save(tmp / "s1.npy", s1)

        # Realistic BF16-rounded FP32 inputs (matching v16c/v32c_pre_512_768_round_wmma output)
        x16 = _bf16_round_f32(rng.normal(0.0, 0.25, size=(16, 768)).astype("<f4"))
        x32 = _bf16_round_f32(rng.normal(0.0, 0.25, size=(32, 768)).astype("<f4"))
        np.save(tmp / "x16.npy", x16.reshape(-1).view("<i4"))
        np.save(tmp / "x32.npy", x32.reshape(-1).view("<i4"))

        # Build test cases covering every cnt regime + scale path
        cases = [
            (
                "v16_cold_only", 16, True,
                [
                    (3, [(0, 0)]),
                    (17, [(1, 2), (5, 4)]),
                    (ov_expert, [(2, 1), (7, 3), (11, 8)]),
                    (raw_expert, [(4, 5), (9, 9), (15, 0)]),
                ],
            ),
            (
                "v16_hot_wmma", 16, False,
                [
                    (3, [(i, i % 10) for i in range(4)]),
                    (ov_expert, [(i, (i + 3) % 10) for i in range(8)]),
                    (raw_expert, [(i, (i + 5) % 10) for i in range(16)]),
                ],
            ),
            (
                "v16_mixed", 16, False,
                [
                    (3, [(0, 0)]),
                    (17, [(1, 1), (2, 2)]),
                    (42, [(3, 3), (4, 4), (5, 5)]),
                    (105, [(i, 6) for i in range(4)]),
                    (ov_expert, [(i, 7) for i in range(7)]),
                    (raw_expert, [(i, 8) for i in range(12)]),
                ],
            ),
            (
                "v32_cold_only", 32, True,
                [
                    (3, [(0, 0)]),
                    (17, [(15, 2), (31, 4)]),
                    (ov_expert, [(2, 1), (19, 3), (28, 8)]),
                    (raw_expert, [(4, 5), (17, 9), (30, 0)]),
                ],
            ),
            (
                "v32_hot_1tile", 32, False,
                [
                    (3, [(i, 0) for i in range(4)]),
                    (ov_expert, [(i * 2, 1) for i in range(10)]),
                    (raw_expert, [(i + 16, 2) for i in range(16)]),
                ],
            ),
            (
                "v32_hot_2tile", 32, False,
                [
                    (105, [(i, 0) for i in range(17)]),
                    (ov_expert, [(i, 1) for i in range(24)]),
                    (raw_expert, [(i, 2) for i in range(32)]),
                ],
            ),
            (
                "v32_mixed", 32, False,
                [
                    (3, [(0, 0)]),
                    (17, [(1, 1), (20, 2)]),
                    (42, [(3, 3), (18, 4), (29, 5)]),
                    (105, [(i, 6) for i in range(5)]),
                    (ov_expert, [(i, 7) for i in range(16)]),
                    (raw_expert, [(i, 8) for i in range(20)]),
                ],
            ),
        ]

        # Extract shared targets + transitive helpers (func.call & low.invoke) + kernels
        parts = []
        for tname in ("qt_km_dec_w32", "qt_km_pf_w32"):
            m = re.search(rf"^amdgpu\.target<[^>]+>\s+@{tname}\b[^\n]*$", src, re.M)
            assert m, f"Missing target @{tname}"
            parts.append(m.group(0))
        kern_texts = [
            _specialize_indirect(_extract_kernel(src, "v16_moe_w1"), 64, 8, 64),
            _specialize_indirect(_extract_kernel(src, "v16_moe_w1_cold"), 64, 8, 64),
            _specialize_indirect(_extract_kernel(src, "v16_moe_w1_hot_wmma"), 32, 8, 128),
            _specialize_indirect(_extract_kernel(src, "v32_moe_w1"), 64, 8, 64),
            _specialize_indirect(_extract_kernel(src, "v32_moe_w1_cold"), 64, 8, 64),
            _specialize_indirect(_extract_kernel(src, "v32_moe_w1_hot_wmma"), 32, 8, 128),
        ]
        seen_fns, ordered_fns = set(), []
        queue = list(kern_texts)
        while queue:
            cur = queue.pop()
            for sym in re.findall(r"(?:func\.call|low\.invoke) @([A-Za-z0-9_]+)\(", cur):
                if sym not in seen_fns:
                    seen_fns.add(sym)
                    ftxt = _extract_func(src, sym)
                    ordered_fns.append(ftxt)
                    queue.append(ftxt)
        parts.extend(reversed(ordered_fns))
        parts.extend(kern_texts)

        for cname, batch, _, assigns in cases:
            pa, pc, ph, na, nc, nh = _make_plans(batch, assigns)
            np.save(tmp / f"{cname}_pa.npy", pa.reshape(-1))
            np.save(tmp / f"{cname}_pc.npy", pc.reshape(-1))
            np.save(tmp / f"{cname}_ph.npy", ph.reshape(-1))
            n_in = N_IN_16 if batch == 16 else N_IN_32
            n_out = N_OUT_16 if batch == 16 else N_OUT_32
            n_pa = N_PLAN_ALL_16 if batch == 16 else N_PLAN_ALL_32
            n_pc = N_PLAN_COLD_16 if batch == 16 else N_PLAN_COLD_32
            n_ph = N_PLAN_HOT_16 if batch == 16 else N_PLAN_HOT_32
            parts.append(f"""check.case public @{cname} {{
  %w1 = check.file.read.npy path("{tmp / 'w1.npy'}") : tensor<{N_W1}xi32>
  %s1 = check.file.read.npy path("{tmp / 's1.npy'}") : tensor<{N_S1}xi32>
  %x = check.file.read.npy path("{tmp / f'x{batch}.npy'}") : tensor<{n_in}xi32>
  %pa = check.file.read.npy path("{tmp / f'{cname}_pa.npy'}") : tensor<{n_pa}xi32>
  %pc = check.file.read.npy path("{tmp / f'{cname}_pc.npy'}") : tensor<{n_pc}xi32>
  %ph = check.file.read.npy path("{tmp / f'{cname}_ph.npy'}") : tensor<{n_ph}xi32>
  %y_ref = check.generate.fill value(0) : tensor<{n_out}xi32>
  %y_new = check.generate.fill value(0) : tensor<{n_out}xi32>
  kernel.launch @v{batch}_moe_w1(%x, %w1, %s1, %pa, %y_ref) : (tensor<{n_in}xi32>, tensor<{N_W1}xi32>, tensor<{N_S1}xi32>, tensor<{n_pa}xi32>, tensor<{n_out}xi32>)
  kernel.launch @v{batch}_moe_w1_cold(%x, %w1, %s1, %pc, %y_new) : (tensor<{n_in}xi32>, tensor<{N_W1}xi32>, tensor<{N_S1}xi32>, tensor<{n_pc}xi32>, tensor<{n_out}xi32>)
  kernel.launch @v{batch}_moe_w1_hot_wmma(%x, %w1, %s1, %ph, %y_new) : (tensor<{n_in}xi32>, tensor<{N_W1}xi32>, tensor<{N_S1}xi32>, tensor<{n_ph}xi32>, tensor<{n_out}xi32>)
  check.file.write.npy value(%y_ref) path("{cname}_ref.npy") mode(always) : tensor<{n_out}xi32>
  check.file.write.npy value(%y_new) path("{cname}_new.npy") mode(always) : tensor<{n_out}xi32>
  check.return
}}""")

        ir_path = tmp / "parity.loom"
        ir_path.write_text("\n\n".join(parts) + "\n")
        res = subprocess.run(
            [loom_test, str(ir_path), "--target=amdgpu:gfx1151", f"--device={device}", f"--file-output-root={tmp}"],
            cwd=tmp, text=True, capture_output=True,
        )
        if res.returncode != 0:
            raise SystemExit(f"loom-test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        print(f"GPU PARITY ({device}, amdgpu:gfx1151):")
        for cname, batch, expect_exact, assigns in cases:
            y_ref = _bf16_i32_to_f32(np.load(tmp / f"{cname}_ref.npy")).reshape(batch, 10, 4096)
            y_new = _bf16_i32_to_f32(np.load(tmp / f"{cname}_new.npy")).reshape(batch, 10, 4096)
            assert np.isfinite(y_new).all(), f"{cname}: non-finite values"
            # Verify assigned slots are non-zero and unassigned slots remained zero
            assigned_mask = np.zeros((batch, 10), dtype=bool)
            for _, pairs in assigns:
                for tok, slot in pairs:
                    assigned_mask[tok, slot] = True
            assert np.count_nonzero(y_new[assigned_mask]) > 0, f"{cname}: assigned outputs are all zeros!"
            assert np.count_nonzero(y_new[~assigned_mask]) == 0, f"{cname}: wrote to unassigned slot!"

            diff = np.abs(y_new - y_ref)
            max_abs = float(diff.max())
            # Compute exact BF16 ULP distance (since outputs are BF16 in [0, 256])
            u_ref = y_ref.view("<u4") >> 16
            u_new = y_new.view("<u4") >> 16
            ulp_diff = np.abs(u_ref.astype(np.int64) - u_new.astype(np.int64))
            # Partition assigned slots into cold (cnt < 4, exact 0-ULP) and hot (cnt >= 4, BF16 WMMA)
            cold_mask = np.zeros((batch, 10), dtype=bool)
            hot_mask = np.zeros((batch, 10), dtype=bool)
            for _, pairs in assigns:
                target_mask = hot_mask if len(pairs) >= 4 else cold_mask
                for tok, slot in pairs:
                    target_mask[tok, slot] = True
            cold_max = float(diff[cold_mask].max()) if cold_mask.any() else 0.0
            assert cold_max == 0.0, f"{cname}: cold path not 0-ULP (cold_max={cold_max})"

            if hot_mask.any():
                hot_diff = diff[hot_mask]
                hot_rms = float(np.sqrt(np.mean(hot_diff * hot_diff)))
                hot_max_abs = float(hot_diff.max())
                hot_max_ulp = int(ulp_diff[hot_mask].max())
                hot_exact_pct = 100.0 * float((hot_diff == 0.0).mean())
                hot_slots = int(hot_mask.sum())
            else:
                hot_rms = 0.0
                hot_max_abs = 0.0
                hot_max_ulp = 0
                hot_exact_pct = 100.0
                hot_slots = 0

            if expect_exact:
                assert max_abs == 0.0, f"{cname}: expected 0-ULP, got max_abs={max_abs}"
            else:
                assert hot_mask.any(), f"{cname}: expected hot assignments"
                assert hot_max_ulp <= 4 and hot_rms <= 2e-3, (
                    f"{cname}: hot error too large (hot_max_ulp={hot_max_ulp}, "
                    f"hot_max_abs={hot_max_abs}, hot_rms={hot_rms})"
                )
            nz = int(np.count_nonzero(y_new[assigned_mask]))
            tot = int(y_new[assigned_mask].size)
            print(
                f"  PASS {cname:15s}: cold_max={cold_max:.1e} | hot_slots={hot_slots:2d} "
                f"hot_exact={hot_exact_pct:5.2f}% hot_ulp={hot_max_ulp} "
                f"hot_max_abs={hot_max_abs:.4e} hot_rms={hot_rms:.4e} | nonzero={nz}/{tot}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--device", default="amdgpu")
    args = ap.parse_args()
    src = LLM_PATH.read_text(encoding="utf-8")
    check_graph(src)
    if not args.static_only:
        run_gpu_parity(src, args.device)


if __name__ == "__main__":
    main()
